//! Mandatory per-request GitLab membership checks in multi-project mode.
use super::*;
use std::collections::HashMap;
pub(super) struct Policy {
    projects: HashMap<String, Vec<u64>>,
    root: std::path::PathBuf,
    pub(super) api: String,
    pub(super) token: String,
    pub(super) client: reqwest::Client,
}
impl Policy {
    pub(super) fn load(bind: IpAddr, authenticated: bool) -> R<Option<Arc<Self>>> {
        let Some(map) = env::var_os("AMPERE_PROJECTS") else {
            return Ok(None);
        };
        if !authenticated {
            return Err("project mode requires Keycloak".into());
        }
        let projects: HashMap<String, Vec<u64>> =
            serde_json::from_str(map.to_str().ok_or("invalid project map")?)?;
        if projects.is_empty()
            || projects.keys().any(|s| {
                s.is_empty()
                    || s.len() > 64
                    || !s
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            })
        {
            return Err("invalid tenant name".into());
        }
        let api = env::var("GITLAB_API")?.trim_end_matches('/').to_owned();
        let url = reqwest::Url::parse(&api)?;
        if url.scheme() != "https"
            && !(bind.is_loopback()
                && url.scheme() == "http"
                && url.host_str() == Some("127.0.0.1"))
        {
            return Err("GitLab requires HTTPS".into());
        }
        let token = env::var("GITLAB_READ_TOKEN")?;
        if token.is_empty() {
            return Err("missing GitLab credential".into());
        }
        let root = std::path::PathBuf::from(
            env::var("AMPERE_ROOT").unwrap_or_else(|_| "collections".into()),
        );
        std::fs::create_dir_all(&root)?;
        Ok(Some(Arc::new(Self {
            root,
            projects,
            api,
            token,
            client: reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs(5))
                .build()?,
        })))
    }
    pub(super) async fn file(
        &self,
        headers: &HeaderMap,
        claims: &V,
        op: &str,
    ) -> Result<String, Code> {
        let get = |k: &str| {
            headers
                .get(k)
                .and_then(|s| s.to_str().ok())
                .ok_or(Code::FORBIDDEN)
        };
        let tenant = get("x-ampere-tenant")?;
        let id = get("x-gitlab-project")?
            .parse::<u64>()
            .map_err(|_| Code::FORBIDDEN)?;
        if claims["ampere_tenant"] != tenant
            || !self.projects.get(tenant).is_some_and(|p| p.contains(&id))
        {
            return Err(Code::FORBIDDEN);
        }
        let u = &claims["gitlab_user_id"];
        let uid = u
            .as_u64()
            .or_else(|| u.as_str()?.parse().ok())
            .filter(|x| *x > 0)
            .ok_or(Code::FORBIDDEN)?;
        let res = self
            .client
            .get(format!("{}/projects/{id}/members/all/{uid}", self.api))
            .header("PRIVATE-TOKEN", &self.token)
            .send()
            .await
            .map_err(|_| Code::SERVICE_UNAVAILABLE)?;
        if !res.status().is_success() {
            return Err(if res.status().is_server_error() {
                Code::SERVICE_UNAVAILABLE
            } else {
                Code::FORBIDDEN
            });
        }
        let m = res
            .json::<V>()
            .await
            .map_err(|_| Code::SERVICE_UNAVAILABLE)?;
        let minimum = if op == "sync" {
            40
        } else if matches!(op, "upsert" | "delete" | "graphify") {
            30
        } else {
            20
        };
        if m["id"] != uid
            || m["state"] != "active"
            || m["access_level"].as_u64().unwrap_or(0) < minimum
            || m.get("membership_state").is_some_and(|s| s != "active")
        {
            return Err(Code::FORBIDDEN);
        }
        self.root
            .join(format!("{tenant}-{id}.sqlite"))
            .into_os_string()
            .into_string()
            .map_err(|_| Code::INTERNAL_SERVER_ERROR)
    }
}
