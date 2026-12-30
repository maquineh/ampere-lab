//! Fetch an immutable GitLab tree. Only changed source files are read and embedded.
use super::*;
use std::collections::BTreeMap;
type Files = BTreeMap<String, String>;
static LOCK: Mutex<()> = Mutex::const_new(());
fn sha(x: &str) -> bool {
    matches!(x.len(), 40 | 64) && x.bytes().all(|b| b.is_ascii_hexdigit())
}
fn source(path: &str) -> bool {
    !path.split('/').any(|part| {
        part.is_empty()
            || part.starts_with('.')
            || matches!(part, "vendor" | "node_modules" | "target" | "dist")
    }) && matches!(
        path.rsplit('.').next(),
        Some("rs" | "py" | "java" | "ts" | "js" | "vue" | "go" | "kt" | "cs" | "md" | "php")
    ) && !["password", "credential", "secret", "token."]
        .iter()
        .any(|s| path.to_lowercase().contains(s))
}
struct Repo<'a> {
    policy: &'a Policy,
    root: String,
}
impl Repo<'_> {
    fn get(&self, suffix: &str) -> reqwest::RequestBuilder {
        self.policy
            .client
            .get(format!("{}/{}", self.root, suffix))
            .header("PRIVATE-TOKEN", &self.policy.token)
    }
    async fn head(&self, branch: &str) -> R<String> {
        let mut u = reqwest::Url::parse(&format!("{}/branches/", self.root))?;
        u.path_segments_mut()
            .map_err(|_| "url")?
            .pop_if_empty()
            .push(branch);
        let data = self
            .policy
            .client
            .get(u)
            .header("PRIVATE-TOKEN", &self.policy.token)
            .send()
            .await?
            .error_for_status()?
            .json::<V>()
            .await?;
        Ok(data["commit"]["id"]
            .as_str()
            .filter(|s| sha(s))
            .ok_or("bad head")?
            .into())
    }
    async fn tree(&self, rev: &str) -> R<Files> {
        let mut files = Files::new();
        for page in 1..=200 {
            let res = self
                .get("tree")
                .query(&[
                    ("ref", rev),
                    ("recursive", "true"),
                    ("per_page", "100"),
                    ("page", &page.to_string()),
                ])
                .send()
                .await?
                .error_for_status()?;
            let next = res
                .headers()
                .get("x-next-page")
                .map(|v| v.to_str().unwrap_or("?").to_owned());
            let items = res.json::<Vec<V>>().await?;
            let count = items.len();
            for item in items {
                let path = item["path"].as_str().ok_or("bad path")?;
                if item["type"] != "blob" || item["mode"] == "120000" || !source(path) {
                    continue;
                }
                let blob = item["id"].as_str().filter(|s| sha(s)).ok_or("bad blob")?;
                if files.insert(path.into(), blob.into()).is_some() {
                    return Err("duplicate file".into());
                }
            }
            match next.as_deref() {
                Some("") => return Ok(files),
                None if count < 100 => return Ok(files),
                Some(x) if x.parse::<usize>()? != page + 1 => return Err("pagination".into()),
                _ => {}
            }
        }
        Err("tree exceeds 200 pages".into())
    }
    async fn raw(&self, blob: &str) -> R<String> {
        let mut res = self
            .get(&format!("blobs/{blob}/raw"))
            .send()
            .await?
            .error_for_status()?;
        let mut data = vec![];
        while let Some(bytes) = res.chunk().await? {
            if data.len() + bytes.len() > 512 * 1024 {
                return Err("oversized source".into());
            }
            data.extend_from_slice(&bytes)
        }
        Ok(String::from_utf8(data)?)
    }
}
fn previous(db: &Connection) -> R<(String, Files)> {
    use rusqlite::OptionalExtension;
    let state: Option<(String, String)> = db
        .query_row(
            "select rev,files from git_state where singleton=1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    match state {
        Some((s, f)) => Ok((s, serde_json::from_str(&f)?)),
        None => Ok(Default::default()),
    }
}
fn chunks(path: &str, blob: &str, rev: &str, body: &str, items: &mut Vec<V>) -> R<()> {
    let lines: Vec<_> = body.lines().collect();
    let mut start = 0;
    while start < lines.len() {
        let mut end = start + 1;
        let mut size = lines[start].len();
        if size > 4096 {
            return Err("long line".into());
        }
        while end < lines.len() && end - start < 16 && size + lines[end].len() < 420 {
            size += lines[end].len() + 1;
            end += 1
        }
        let body = lines[start..end].join("\n");
        if body.chars().any(char::is_alphanumeric) {
            items.push(json!({"id":format!("git:{path}:{}",start+1),"text":body,
 "metadata":{"path":path,"blob":blob,"sha":rev,"line":start+1,"end":end}}));
            if items.len() > 5000 {
                return Err("too many changed chunks".into());
            }
        }
        start = end;
    }
    Ok(())
}
fn publish(file: String, old: String, rev: String, files: Files, batch: V) -> R<V> {
    let mut e = Engine::open(file)?;
    let db =
        e.db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let (current, before) = previous(&db)?;
    if current != old {
        return Err("concurrent update".into());
    }
    check_profile(&db, true)?;
    let mut index = persisted_index(&db)?;
    let mut obsolete = vec![];
    {
        let mut stmt = db.prepare("select id,body from embeddings where id glob 'git:*'")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let data: V = serde_json::from_str(&row.get::<_, String>(1)?)?;
            let p = data["metadata"]["path"]
                .as_str()
                .ok_or("invalid git document")?;
            if files.get(p).is_none() || before.get(p) != files.get(p) {
                obsolete.push(row.get::<_, String>(0)?)
            }
        }
    }
    for id in &obsolete {
        let req = json!({"op":"delete","id":id});
        write_rows(&db, &req)?;
        update_index(&mut index, &req)?;
    }
    let count = write_rows(&db, &batch)?;
    if count > 0 {
        update_index(&mut index, &batch)?
    }
    if count > 0 || !obsolete.is_empty() {
        let idx = match index {
            Some(i) => i,
            None => Index::build(Index::read_rows(&db)?)?,
        };
        db.execute(
            "insert or replace into snapshot05 values(1,?)",
            [serde_json::to_vec(&idx)?],
        )?;
    }
    db.execute(
        "insert or replace into git_state values(1,?,?)",
        params![rev, serde_json::to_string(&files)?],
    )?;
    db.commit()?;
    Ok(json!({"sha":rev,"upserted":count,"removed":obsolete.len(),"files":files.len()}))
}
async fn run(a: &App, h: &HeaderMap, file: String) -> R<V> {
    let _guard = LOCK.try_lock().map_err(|_| "sync in progress")?;
    let policy = a.policy.as_ref().ok_or("project mode required")?;
    let tenant = h["x-ampere-tenant"].to_str()?;
    let project = h["x-gitlab-project"].to_str()?.parse::<u64>()?;
    let refs: Files = serde_json::from_str(&env::var("AMPERE_GIT_REFS")?)?;
    let branch = refs
        .get(&format!("{tenant}:{project}"))
        .filter(|x| !x.is_empty())
        .ok_or("branch not approved")?;
    let repo = Repo {
        root: format!("{}/projects/{project}/repository", policy.api),
        policy,
    };
    let rev = repo.head(branch).await?;
    let path = file.clone();
    let (old, before) = tokio::task::spawn_blocking(move || {
        (|| -> R<_> {
            let db = Engine::open(path)?.db;
            check_profile(&db, false)?;
            previous(&db)
        })()
        .map_err(|e| e.to_string())
    })
    .await??;
    if old == rev {
        return Ok(json!({"sha":rev,"unchanged":true,"upserted":0,"removed":0}));
    }
    let files = repo.tree(&rev).await?;
    let mut items = vec![];
    for (path, blob) in &files {
        if before.get(path) != Some(blob) {
            chunks(path, blob, &rev, &repo.raw(blob).await?, &mut items)?
        }
    }
    let batch = tokio::task::spawn_blocking(move || {
        text::prepare(json!({"op":"upsert","items":items})).map_err(|e| e.to_string())
    })
    .await??;
    if repo.head(branch).await? != rev {
        return Err("branch advanced".into());
    }
    if a.allow(h, "sync").await.ok().flatten() != Some(file.clone()) {
        return Err("membership changed".into());
    }
    Ok(tokio::task::spawn_blocking(move || {
        publish(file, old, rev, files, batch).map_err(|e| e.to_string())
    })
    .await??)
}
pub(super) async fn endpoint(State(a): State<App>, h: HeaderMap) -> Response {
    let file = match a.allow(&h, "sync").await {
        Ok(Some(p)) => p,
        Ok(None) => return Code::FORBIDDEN.into_response(),
        Err(c) => return c.into_response(),
    };
    match run(&a, &h, file).await {
        Ok(result) => Json(json!({"result":result})).into_response(),
        Err(e) => {
            eprintln!("GitLab sync: {e}");
            (Code::CONFLICT,Json(json!({"error":"sync aborted; check configuration, membership, limits and branch revision"}))).into_response()
        }
    }
}
