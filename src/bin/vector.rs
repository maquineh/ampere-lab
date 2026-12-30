//! One JSON request and response per line. SQLite is authoritative.
use ampere_lab::LabResult as R;
use rusqlite::{params, Connection};
use serde_json::{json, Value as V};
use std::io::{self, BufRead};
#[path = "vector/graph.rs"]
mod graph;
#[cfg(feature = "neural")]
#[path = "vector/neural.rs"]
mod neural;
#[path = "vector/server.rs"]
mod server;
#[path = "vector/text.rs"]
mod text;
use graph::Graph;
use std::sync::atomic::{AtomicU64, Ordering};
static HITS: AtomicU64 = AtomicU64::new(0);
static LOADS: AtomicU64 = AtomicU64::new(0);
type Vec32 = Vec<f32>;
fn vector(x: &V) -> R<Vec32> {
    let mut v: Vec32 = serde_json::from_value(x.clone())?;
    let norm = v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    if v.len() > 8192 || norm == 0. || !norm.is_finite() {
        return Err("expected finite nonzero vector of dimension 1..8192".into());
    }
    for a in &mut v {
        *a = (*a as f64 / norm) as f32
    }
    Ok(v)
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn dist(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}
fn closest(x: &[f32], c: &[Vec32]) -> usize {
    (0..c.len())
        .min_by(|&a, &b| dist(x, &c[a]).total_cmp(&dist(x, &c[b])))
        .unwrap()
}
// Deterministic training on a bounded sample.
fn train(sample: &[&[f32]], k: usize) -> Vec<Vec32> {
    let mut c: Vec<_> = (0..k)
        .map(|i| sample[i * sample.len() / k].to_vec())
        .collect();
    for _ in 0..6 {
        let mut sums = vec![vec![0.; sample[0].len()]; k];
        let mut counts = vec![0; k];
        for &x in sample {
            let i = closest(x, &c);
            counts[i] += 1;
            for (s, v) in sums[i].iter_mut().zip(x) {
                *s += v
            }
        }
        for i in 0..k {
            if counts[i] > 0 {
                for (v, s) in c[i].iter_mut().zip(&sums[i]) {
                    *v = *s / counts[i] as f32
                }
            }
        }
    }
    c
}
#[derive(serde::Serialize, serde::Deserialize)]
struct Row {
    id: String,
    #[serde(skip)]
    x: Vec32,
    #[serde(skip)]
    meta: V,
    code: Vec<u8>,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct Index {
    graph: Graph,
    #[cfg(feature = "gpu")]
    #[serde(skip)]
    gpu: Option<ampere_lab::tensor::PagedTensorIndex>,
    rows: Vec<Row>,
    centers: Vec<Vec32>,
    lists: Vec<Vec<usize>>,
    books: Vec<Vec<Vec32>>,
    width: usize,
}
impl Index {
    fn read_rows(db: &Connection) -> R<Vec<Row>> {
        let mut rows = vec![];
        let mut stmt = db.prepare("select id,body from embeddings order by id")?;
        let mut cursor = stmt.query([])?;
        while let Some(r) = cursor.next()? {
            let v: V = serde_json::from_str(&r.get::<_, String>(1)?)?;
            rows.push(Row {
                id: r.get(0)?,
                x: vector(&v["vector"])?,
                meta: v["metadata"].clone(),
                code: vec![],
            });
        }
        Ok(rows)
    }
    fn build(mut rows: Vec<Row>) -> R<Self> {
        let n = rows.len();
        if n == 0 {
            return Ok(Self {
                rows,
                graph: Graph::default(),
                #[cfg(feature = "gpu")]
                gpu: None,
                centers: vec![],
                lists: vec![],
                books: vec![],
                width: 1,
            });
        }
        let d = rows[0].x.len();
        if rows.iter().any(|r| r.x.len() != d) {
            return Err("mixed dimensions".into());
        }
        let width = d.div_ceil(8);
        let count = n.min(2048);
        let sample: Vec<_> = (0..count)
            .map(|i| rows[i * n / count].x.as_slice())
            .collect();
        let centers = train(&sample, ((n as f64).sqrt() as usize).min(64));
        // Global (non-residual) product quantizer with one byte per subvector.
        let books: Vec<_> = (0..d)
            .step_by(width)
            .map(|j| {
                let part: Vec<_> = sample.iter().map(|x| &x[j..d.min(j + width)]).collect();
                train(&part, count.min(64))
            })
            .collect();
        let mut lists = vec![vec![]; centers.len()];
        for (i, r) in rows.iter_mut().enumerate() {
            lists[closest(&r.x, &centers)].push(i);
            r.code =
                r.x.chunks(width)
                    .zip(&books)
                    .map(|(x, b)| closest(x, b) as u8)
                    .collect();
        }
        let mut graph = Graph::default();
        for i in 0..n {
            graph.insert(&rows, i);
        }
        Ok(Self {
            graph,
            #[cfg(feature = "gpu")]
            gpu: None,
            rows,
            centers,
            lists,
            books,
            width,
        })
    }
    // Keep large embeddings and metadata only in the authoritative SQLite rows.
    fn restore(&mut self, db: &Connection) -> R<()> {
        let mut stmt = db.prepare("select body from embeddings where id=?")?;
        for row in &mut self.rows {
            let raw: String = stmt.query_row([&row.id], |r| r.get(0))?;
            let data: V = serde_json::from_str(&raw)?;
            row.x = vector(&data["vector"])?;
            row.meta = data["metadata"].clone();
        }
        Ok(())
    }
    fn remove(&mut self, id: &str) {
        if let Some(i) = self.rows.iter().position(|r| r.id == id) {
            self.rows.remove(i);
            self.graph.remove(i, &self.rows);
            for list in &mut self.lists {
                list.retain(|&v| v != i);
                for v in list {
                    if *v > i {
                        *v -= 1
                    }
                }
            }
        }
    }
    fn put(&mut self, v: &V) -> R<()> {
        let id = v["id"].as_str().ok_or("id")?.to_owned();
        self.remove(&id);
        let x = vector(&v["vector"])?;
        let code = x
            .chunks(self.width)
            .zip(&self.books)
            .map(|(part, b)| closest(part, b) as u8)
            .collect();
        let i = self.rows.len();
        self.lists[closest(&x, &self.centers)].push(i);
        self.rows.push(Row {
            id,
            x,
            code,
            meta: v["metadata"].clone(),
        });
        self.graph.insert(&self.rows, i);
        Ok(())
    }
    fn search(&mut self, v: &V) -> R<V> {
        let q = vector(&v["vector"])?;
        let k = number(v, "k", 5, 100)?;
        let probes = number(v, "probes", 4, 64)?;
        let mode = v
            .get("mode")
            .map_or(Some("ivf"), V::as_str)
            .ok_or("invalid mode")?;
        if !matches!(
            mode,
            "flat" | "ivf" | "pq" | "rerank" | "gpu" | "hnsw" | "hybrid"
        ) {
            return Err("unknown mode".into());
        }
        let filter = v.get("filter").cloned().unwrap_or(json!({}));
        let filter = filter.as_object().ok_or("filter must be an object")?;
        if self.rows.is_empty() {
            return Ok(json!([]));
        }
        if q.len() != self.rows[0].x.len() {
            return Err("dimension mismatch".into());
        }
        let mut order: Vec<_> = (0..self.centers.len())
            .map(|i| (dist(&q, &self.centers[i]), i))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        if mode != "flat" && mode != "hybrid" {
            order.truncate(probes)
        }
        let mut lut = vec![];
        if matches!(mode, "pq" | "rerank") {
            for (part, book) in q.chunks(self.width).zip(&self.books) {
                lut.push(book.iter().map(|c| dot(part, c)).collect::<Vec<_>>())
            }
        }
        let allowed = |i: usize| {
            filter
                .iter()
                .all(|(key, val)| self.rows[i].meta.get(key) == Some(val))
        };
        let candidates: Vec<usize> = if mode == "hnsw" {
            let ef = number(v, "ef", 64, 4096)?.max(k);
            let mut ids: Vec<_> = self
                .graph
                .search(&self.rows, &q, ef)
                .into_iter()
                .filter(|&i| allowed(i))
                .collect();
            if ids.len() < k {
                ids = (0..self.rows.len()).filter(|&i| allowed(i)).collect()
            }
            ids
        } else {
            order
                .iter()
                .flat_map(|&(_, j)| self.lists[j].iter().copied())
                .filter(|&i| allowed(i))
                .take(if mode == "gpu" { 2_000_001 } else { usize::MAX })
                .collect()
        };
        let mut scores: Vec<(usize, f32)> = vec![];
        if mode == "gpu" {
            #[cfg(not(feature = "gpu"))]
            return Err("build vector with --features gpu".into());
            #[cfg(feature = "gpu")]
            if !candidates.is_empty() {
                if k > 32 || candidates.len() > 2_000_000 {
                    return Err("GPU supports K up to 32 and up to 2M candidates".into());
                }
                if self.gpu.is_none() {
                    self.gpu = Some(ampere_lab::tensor::PagedTensorIndex::new(
                        self.rows.len(),
                        q.len(),
                        0,
                    )?);
                    LOADS.fetch_add(1, Ordering::Relaxed);
                } else {
                    HITS.fetch_add(1, Ordering::Relaxed);
                }
                let rows = &self.rows;
                scores = self
                    .gpu
                    .as_mut()
                    .unwrap()
                    .search(&q, candidates, k, |i| &rows[i].x)?;
            }
        } else {
            for i in candidates {
                let r = &self.rows[i];
                let score = if matches!(mode, "pq" | "rerank") {
                    r.code
                        .iter()
                        .enumerate()
                        .map(|(j, &a)| lut[j][a as usize])
                        .sum()
                } else {
                    dot(&q, &r.x)
                };
                scores.push((i, score));
            }
        }
        if mode == "hybrid" {
            text::fuse(
                &self.rows,
                v["text"].as_str().ok_or("missing text")?,
                &mut scores,
            );
        }
        scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if mode == "rerank" {
            scores.truncate(16 * k);
            for (i, s) in &mut scores {
                *s = dot(&q, &self.rows[*i].x)
            }
            scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        }
        Ok(V::Array(
            scores
                .iter()
                .take(k)
                .map(|&(i, s)| json!({"id":self.rows[i].id,"score":s,"metadata":self.rows[i].meta}))
                .collect(),
        ))
    }
}
fn number(v: &V, key: &str, default: usize, max: usize) -> R<usize> {
    let Some(a) = v.get(key) else {
        return Ok(default);
    };
    let x = a.as_f64().ok_or("expected number")?;
    if x.fract() != 0. || x < 1. || x > max as f64 {
        return Err(format!("invalid {key}").into());
    }
    Ok(x as usize)
}
fn write_rows(db: &Connection, v: &V) -> R<usize> {
    match v["op"].as_str() {
        Some("upsert") => {
            let items = v["items"].as_array().ok_or("missing items")?;
            let mut dim = db.query_row("select min(dim) from embeddings", [], |r| {
                r.get::<_, Option<usize>>(0)
            })?;
            for row in items {
                let id = row["id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or("missing id")?;
                let x = vector(&row["vector"])?;
                if *dim.get_or_insert(x.len()) != x.len() {
                    return Err("dimension mismatch".into());
                }
                if row.get("metadata").is_some_and(|m| !m.is_object()) {
                    return Err("metadata must be an object".into());
                }
                db.execute(
                    "insert or replace into embeddings values(?,?,?)",
                    params![id, x.len(), row.to_string()],
                )?;
            }
            Ok(items.len())
        }
        Some("delete") => Ok(db.execute(
            "delete from embeddings where id=?",
            [v["id"].as_str().ok_or("missing id")?],
        )?),
        _ => Err("unknown write operation".into()),
    }
}

fn update_index(index: &mut Option<Index>, v: &V) -> R<()> {
    if let Some(current) = index {
        #[cfg(feature = "gpu")]
        {
            current.gpu = None;
        }
        if v["op"] == "upsert" {
            let items = v["items"].as_array().ok_or("missing items")?;
            if current.rows.is_empty()
                || (current.centers.len() < 64
                    && current.rows.len() + items.len() >= 4 * current.centers.len().pow(2))
            {
                *index = None;
            } else {
                for item in items {
                    current.put(item)?;
                }
            }
        } else {
            current.remove(v["id"].as_str().ok_or("missing id")?);
        }
    }
    Ok(())
}
fn export(db: &Connection) -> R<V> {
    let mut stmt = db.prepare("select body from embeddings order by id")?;
    let mut rows = stmt.query([])?;
    let mut out = vec![];
    while let Some(r) = rows.next()? {
        out.push(serde_json::from_str::<V>(&r.get::<_, String>(0)?)?)
    }
    Ok(V::Array(out))
}

fn persisted_index(db: &Connection) -> R<Option<Index>> {
    use rusqlite::OptionalExtension;
    let bytes: Option<Vec<u8>> = db
        .query_row("select body from snapshot05 where id=1", [], |r| r.get(0))
        .optional()?;
    let mut index: Option<Index> = bytes.and_then(|b| serde_json::from_slice(&b).ok());
    if let Some(index) = &mut index {
        index.restore(db)?;
    }
    Ok(index)
}

// A cold read may train outside its read transaction. Only persist that result
// if SQLite still sees the same version. A competing writer can take priority.
fn save_if_current(db: &mut Connection, version: i64, index: &Index) -> R<()> {
    let payload = serde_json::to_vec(index)?;
    let tx = db.transaction()?;
    let current: i64 = tx.query_row("pragma data_version", [], |r| r.get(0))?;
    if current == version {
        tx.execute("insert or ignore into snapshot05 values(1,?)", [payload])?;
        tx.commit()?;
    }
    Ok(())
}

fn check_profile(db: &Connection, write: bool) -> R<()> {
    use rusqlite::OptionalExtension;
    let existing: Option<String> = db
        .query_row("select name from encoder07 where singleton=1", [], |r| {
            r.get(0)
        })
        .optional()?;
    let current = text::profile();
    if existing.as_deref().is_some_and(|x| x != current)
        || (existing.is_none()
            && current != "hash384-v1"
            && db.query_row("select exists(select 1 from embeddings)", [], |r| {
                r.get::<_, bool>(0)
            })?)
    {
        return Err("different or unversioned encoder: reindex into a fresh collection".into());
    }
    if write && existing.is_none() {
        db.execute("insert into encoder07 values(1,?)", [current])?;
    }
    Ok(())
}
struct Engine {
    db: Connection,
    cache: Option<Index>,
    last: i64,
}
impl Engine {
    fn open(path: String) -> R<Self> {
        let db = Connection::open(path)?;
        db.execute_batch("create table if not exists embeddings(id text primary key,dim integer not null,body text not null);
 create table if not exists encoder07(singleton integer primary key,name text not null);
 create table if not exists git_state(singleton integer primary key,rev text not null,files text not null);
 create table if not exists snapshot05(id integer primary key, body blob not null);")?;
        for op in ["insert", "update", "delete"] {
            db.execute_batch(&format!("create trigger if not exists invalidate05_{op} after {op} on embeddings begin delete from snapshot05; end;"))?;
        }
        Ok(Self {
            db,
            cache: None,
            last: -1,
        })
    }
    fn run(&mut self, v: V) -> R<V> {
        if v["op"] == "embed" {
            return Ok(json!(text::embed(
                v["text"]
                    .as_str()
                    .filter(|s| s.len() <= 65536)
                    .ok_or("invalid text")?
            )?));
        }
        if v["op"] == "git_context" {
            let mut q=self.db.prepare("select json_extract(body,'$.metadata'),rev from embeddings cross join git_state where id glob 'git:*' order by id")?;
            let mut rows = q.query([])?;
            let mut out = Vec::new();
            let mut size = 0;
            while let Some(r) = rows.next()? {
                let raw: String = r.get(0)?;
                size += raw.len();
                if size > 8 * 1024 * 1024 || out.len() >= 20000 {
                    return Err("context limit".into());
                }
                let mut m: V = serde_json::from_str(&raw)?;
                m["revision"] = json!(r.get::<_, String>(1)?);
                out.push(m);
            }
            return Ok(V::Array(out));
        }
        if v["op"] == "stats" {
            return Ok(self.db.query_row("select count(*),coalesce(max(dim),0) from embeddings",[],|r|Ok(json!({"documents":r.get::<_,i64>(0)?,"dimensions":r.get::<_,i64>(1)?,"encoder":text::profile(),"version":env!("CARGO_PKG_VERSION")})))?);
        }
        let v = text::prepare(v)?;
        let reserved = |r: &V| r["id"].as_str().is_some_and(|id| id.starts_with("git:"));
        if (v["op"] == "upsert"
            && v["items"]
                .as_array()
                .is_some_and(|a| a.iter().any(reserved)))
            || (v["op"] == "delete" && reserved(&v))
        {
            return Err("reserved git: prefix".into());
        }
        let write = matches!(v["op"].as_str(), Some("upsert" | "delete"));
        let tx = self.db.transaction_with_behavior(if write {
            rusqlite::TransactionBehavior::Immediate
        } else {
            rusqlite::TransactionBehavior::Deferred
        })?;
        let version: i64 = tx.query_row("pragma data_version", [], |r| r.get(0))?;
        if version != self.last {
            self.cache = None;
            self.last = version;
        }
        if v["op"] == "export" {
            return export(&tx);
        }
        check_profile(&tx, write)?;
        if !write && v["op"] != "search" {
            return Err("unknown operation".into());
        }
        if self.cache.is_none() {
            self.cache = persisted_index(&tx)?;
        }
        if write {
            let n = write_rows(&tx, &v)?;
            if n > 0 {
                // From here on any error drops the partially changed in-memory index.
                // SQLite rolls back both the documents and the persisted index.
                let mut next = self.cache.take();
                update_index(&mut next, &v)?;
                let index = match next {
                    Some(index) => index,
                    None => Index::build(Index::read_rows(&tx)?)?,
                };
                tx.execute(
                    "insert or replace into snapshot05 values(1,?)",
                    [serde_json::to_vec(&index)?],
                )?;
                tx.commit()?;
                self.cache = Some(index);
            } else {
                tx.commit()?;
            }
            return Ok(json!(n));
        }
        if self.cache.is_none() {
            let rows = Index::read_rows(&tx)?;
            tx.commit()?;
            let index = Index::build(rows)?;
            if let Err(err) = save_if_current(&mut self.db, version, &index) {
                let code = err
                    .downcast_ref::<rusqlite::Error>()
                    .and_then(|e| e.sqlite_error_code());
                if !matches!(
                    code,
                    Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked)
                ) {
                    return Err(err);
                }
            }
            self.cache = Some(index);
        } else {
            tx.commit()?;
        }
        self.cache.as_mut().unwrap().search(&v)
    }
}
fn main() -> R<()> {
    text::init()?;
    let path = std::env::args().nth(1).unwrap_or("ampere.sqlite".into());
    if path == "--serve" {
        return server::start();
    }
    let mut engine = Engine::open(path)?;
    for line in io::stdin().lock().lines() {
        let result = serde_json::from_str(&line?)
            .map_err(Into::into)
            .and_then(|v| engine.run(v));
        println!(
            "{}",
            match result {
                Ok(v) => json!({"result":v}),
                Err(e) => json!({"error":e.to_string()}),
            }
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incremental_snapshot_and_filters() -> R<()> {
        let mut e = Engine::open(":memory:".into())?;
        let items: Vec<_> = (0..128)
            .map(|i| json!({"id":format!("{i}"),"vector":[i+1,1],"metadata":{"bucket":i%2}}))
            .collect();
        e.run(json!({"op":"upsert","items":items}))?;
        let centers = e.cache.as_ref().unwrap().centers.clone();
        for i in 0..10 {
            e.run(json!({"op":"delete","id":i.to_string()}))?;
        }
        e.run(
            json!({"op":"upsert","items":[{"id":"127","vector":[0,1],"metadata":{"bucket":1}}]}),
        )?;
        e.cache = None;
        let q = json!({"op":"search","mode":"hnsw","ef":128,"k":8,"filter":{"bucket":1},"vector":[0,1]});
        let hits = e.run(q.clone())?;
        assert_eq!(hits[0]["id"], "127");
        assert_eq!(hits.as_array().unwrap().len(), 8);
        assert!(hits
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["metadata"]["bucket"] == 1));
        assert_eq!(e.cache.as_ref().unwrap().centers, centers);
        assert!(e.run(json!({"op":"upsert","items":[{"id":"bad","vector":[0,1]},{"id":"error","vector":[1]}]})).is_err());
        assert_eq!(hits, e.run(q)?);
        Ok(())
    }
    #[test]
    fn external_changes() -> R<()> {
        let path = std::env::temp_dir().join(format!(
            "ampere-{}-{}.sqlite",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        let mut e = Engine::open(path.to_string_lossy().into())?;
        e.run(json!({"op":"upsert","items":[{"id":"one","vector":[1,2]}]}))?;
        let writer = Connection::open(&path)?;
        writer.execute("delete from embeddings", [])?;
        save_if_current(&mut e.db, e.last, e.cache.as_ref().unwrap())?;
        let snapshots = || {
            writer.query_row("select count(*) from snapshot05", [], |r| {
                r.get::<_, i64>(0)
            })
        };
        assert_eq!(snapshots()?, 0);
        assert_eq!(e.run(json!({"op":"search","vector":[1,2]}))?, json!([]));
        assert_eq!(snapshots()?, 1);
        drop(writer);
        drop(e);
        std::fs::remove_file(path)?;
        Ok(())
    }
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires CUDA GPU"]
    fn filtered_reuse() -> R<()> {
        let mut e = Engine::open(":memory:".into())?;
        e.run(json!({"op":"upsert","items":[{"id":"one","metadata":{"p":"a"},"vector":[1,0,0,0,0,0,0,0]},{"id":"two","metadata":{"p":"b"},"vector":[0,1,0,0,0,0,0,0]}]}))?;
        let mut q = json!({"op":"search","mode":"gpu","k":2,"vector":[1,0,0,0,0,0,0,0]});
        assert_eq!(e.run(q.clone())?[0]["id"], "one");
        q["filter"] = json!({"p":"b"});
        q["k"] = json!(1);
        assert_eq!(e.run(q.clone())?[0]["id"], "two");
        assert_eq!(LOADS.load(Ordering::Relaxed), 1);
        assert_eq!(HITS.load(Ordering::Relaxed), 1);
        assert!(e
            .run(json!({"op":"upsert","items":[
                {"id":"two","vector":[1,0,0,0,0,0,0,0]}, {"id":"bad","vector":[1]}
            ]}))
            .is_err());
        e.run(json!({"op":"delete","id":"missing"}))?;
        e.run(json!({"op":"upsert","items":[]}))?;
        assert_eq!(e.run(q.clone())?[0]["id"], "two");
        assert_eq!(LOADS.load(Ordering::Relaxed), 1);
        assert_eq!(HITS.load(Ordering::Relaxed), 2);
        e.run(json!({"op":"delete","id":"two"}))?;
        assert!(e.cache.as_ref().unwrap().gpu.is_none());
        assert_eq!(e.run(q)?, json!([]));
        Ok(())
    }
}

#[test]
fn hybrid_filtered() -> R<()> {
    let mut db = Engine::open(":memory:".into())?;
    db.run(json!({"op":"upsert","items":[{"id":"z","text":"oracle erro","vector":[1,0],"metadata":{"group":1}},{"id":"a","text":"redis","vector":[1,0],"metadata":{"group":1}},{"id":"b","text":"oracle","vector":[1,0],"metadata":{"group":2}}]}))?;
    let r = db.run(json!({"op":"search","text":"oracle","vector":[1,0],"filter":{"group":1}}))?;
    assert_eq!(r.as_array().unwrap().len(), 2);
    assert_eq!(r[0]["id"], "z");
    Ok(())
}
#[test]
fn reject_encoder_mismatch() -> R<()> {
    let mut engine = Engine::open(":memory:".into())?;
    engine.run(json!({"op":"upsert","items":[{"id":"a","text":"banco de dados"}]}))?;
    engine
        .db
        .execute("update encoder07 set name='another revision'", [])?;
    assert!(engine.run(json!({"op":"search","text":"banco"})).is_err());
    assert!(engine
        .run(json!({"op":"upsert","items":[{"id":"b","text":"banco"}]}))
        .is_err());
    assert_eq!(engine.run(json!({"op":"stats"}))?["documents"], 1);
    Ok(())
}
