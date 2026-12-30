//! REST client with explicit tenant and project selection.
use crate::LabResult;
use serde_json::{json, Value};
pub struct Client {
    http: reqwest::Client,
    base: String,
    tenant: String,
    project: u64,
    token: String,
}
impl Client {
    pub fn new(base: &str, tenant: &str, project: u64, token: &str) -> LabResult<Self> {
        Ok(Self {
            http: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(30))
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            base: base.trim_end_matches('/').into(),
            tenant: tenant.into(),
            project,
            token: token.into(),
        })
    }
    async fn post(&self, route: &str, body: Value) -> LabResult<Value> {
        let v = self
            .http
            .post(format!("{}/{route}", self.base))
            .bearer_auth(&self.token)
            .header("x-ampere-tenant", &self.tenant)
            .header("x-gitlab-project", self.project.to_string())
            .json(&body)
            .send()
            .await?
            .error_for_status()?
            .json::<Value>()
            .await?;
        Ok(v.get("result").ok_or("missing result")?.clone())
    }
    pub async fn search(&self, text: &str, k: usize) -> LabResult<Value> {
        self.post("search", json!({"text":text,"k":k})).await
    }
    pub async fn upsert(&self, items: Vec<Value>) -> LabResult<Value> {
        self.post("vectors", json!({"items":items})).await
    }
    pub async fn graphify(&self, graph: Value) -> LabResult<Value> {
        self.post("graphify", graph).await
    }
}
