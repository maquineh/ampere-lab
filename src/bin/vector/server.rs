use super::*;
use axum::{
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode as Code},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use jsonwebtoken::{decode, decode_header, jwk::JwkSet, Algorithm, DecodingKey, Validation};
use prost_types::{value::Kind, Struct, Value};
use std::{
    env,
    net::IpAddr,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot, Mutex};
mod pb {
    tonic::include_proto!("ampere");
}
use pb::database_server::{Database, DatabaseServer};
#[path = "scope.rs"]
mod scope;
#[path = "sync.rs"]
mod sync;
use scope::Policy;
type Job = (Option<String>, V, oneshot::Sender<Result<V, String>>);
static REQUESTS: AtomicU64 = AtomicU64::new(0);
static FAILURES: AtomicU64 = AtomicU64::new(0);
static DENIED: AtomicU64 = AtomicU64::new(0);
static MICROS: AtomicU64 = AtomicU64::new(0);
static ROTATE: AtomicU64 = AtomicU64::new(0);
struct Auth {
    issuer: String,
    audience: String,
    keys: Mutex<Option<(Instant, JwkSet)>>,
    client: reqwest::Client,
}
#[derive(Clone)]
struct App {
    policy: Option<Arc<Policy>>,
    workers: Arc<Vec<mpsc::Sender<Job>>>,
    auth: Option<Arc<Auth>>,
}
impl Auth {
    async fn check(&self, bearer: &str, role: &str) -> Result<V, Code> {
        let token = bearer.strip_prefix("Bearer ").ok_or(Code::UNAUTHORIZED)?;
        let header = decode_header(token).map_err(|_| Code::UNAUTHORIZED)?;
        if header.alg != Algorithm::RS256 {
            return Err(Code::UNAUTHORIZED);
        }
        let kid = header.kid.ok_or(Code::UNAUTHORIZED)?;
        let mut cache = self.keys.lock().await;
        if cache
            .as_ref()
            .is_none_or(|(t, _)| t.elapsed() > Duration::from_secs(300))
        {
            let keys = self
                .client
                .get(format!("{}/protocol/openid-connect/certs", self.issuer))
                .send()
                .await
                .and_then(|r| r.error_for_status())
                .map_err(|_| Code::SERVICE_UNAVAILABLE)?
                .json::<JwkSet>()
                .await
                .map_err(|_| Code::SERVICE_UNAVAILABLE)?;
            *cache = Some((Instant::now(), keys));
        }
        let key = cache
            .as_ref()
            .unwrap()
            .1
            .find(&kid)
            .ok_or(Code::UNAUTHORIZED)?;
        let key = DecodingKey::from_jwk(key).map_err(|_| Code::UNAUTHORIZED)?;
        drop(cache);
        let mut rules = Validation::new(Algorithm::RS256);
        rules.set_required_spec_claims(&["exp", "iss", "aud", "sub"]);
        rules.set_issuer(&[&self.issuer]);
        rules.set_audience(&[&self.audience]);
        rules.validate_nbf = true;
        rules.leeway = 0;
        let claims = decode::<V>(token, &key, &rules)
            .map_err(|_| Code::UNAUTHORIZED)?
            .claims;
        if claims["typ"] != "Bearer" {
            return Err(Code::UNAUTHORIZED);
        }
        if !claims["realm_access"]["roles"]
            .as_array()
            .is_some_and(|r| r.iter().any(|x| x == role))
        {
            return Err(Code::FORBIDDEN);
        }
        Ok(claims)
    }
}
impl App {
    async fn allow(&self, h: &HeaderMap, op: &str) -> Result<Option<String>, Code> {
        let role = match op {
            "search" | "stats" | "embed" => "ampere-read",
            "metrics" => "ampere-metrics",
            "sync" => "ampere-index",
            "graphify" | "upsert" | "delete" => "ampere-write",
            _ => return Err(Code::BAD_REQUEST),
        };
        if let Some(a) = &self.auth {
            let result = async {
                let claims = a.check(bearer(h), role).await?;
                if let Some(p) = &self.policy {
                    if op != "metrics" {
                        return p.file(h, &claims, op).await.map(Some);
                    }
                }
                Ok(None)
            }
            .await;
            if result.is_err() {
                DENIED.fetch_add(1, Ordering::Relaxed);
            }
            return result;
        }
        Ok(None)
    }
    async fn federated(&self, h: &HeaderMap, mut v: V) -> Result<V, Code> {
        if self.policy.is_none() {
            return Err(Code::FORBIDDEN);
        }
        let ids = v["projects"]
            .as_array()
            .filter(|a| !a.is_empty() && a.len() <= 12)
            .ok_or(Code::BAD_REQUEST)?;
        let k = number(&v, "k", 5, 32).map_err(|_| Code::BAD_REQUEST)?;
        let mut scopes = vec![];
        for id in ids {
            let id = id
                .as_f64()
                .filter(|i| i.fract() == 0. && *i > 0. && *i < 9007199254740992.)
                .ok_or(Code::BAD_REQUEST)? as u64;
            if scopes.iter().any(|(p, _, _)| *p == id) {
                continue;
            }
            let mut headers = h.clone();
            headers.insert("x-gitlab-project", id.to_string().parse().unwrap());
            let file = self
                .allow(&headers, "search")
                .await?
                .ok_or(Code::FORBIDDEN)?;
            scopes.push((id, file, headers));
        }
        v["op"] = json!("search");
        if v.get("mode").is_none() {
            v["mode"] = json!("flat")
        }
        if !matches!(v["mode"].as_str(), Some("flat" | "gpu" | "hnsw")) {
            return Err(Code::BAD_REQUEST);
        }
        if v.get("vector").is_none() {
            let body = json!({"op":"embed","text":v["text"]});
            v["vector"] = self
                .query(Some(scopes[0].1.clone()), body)
                .await
                .map_err(|_| Code::BAD_REQUEST)?;
        }
        let mut hits = vec![];
        for (id, file, _) in &scopes {
            let rows = self
                .query(Some(file.clone()), v.clone())
                .await
                .map_err(|_| Code::CONFLICT)?;
            for row in rows.as_array().ok_or(Code::INTERNAL_SERVER_ERROR)? {
                let mut hit = row.clone();
                hit["project"] = json!(id);
                hits.push(hit)
            }
        }
        for (_, _, headers) in scopes {
            self.allow(&headers, "search").await?;
        }
        hits.sort_by(|a, b| {
            b["score"]
                .as_f64()
                .unwrap_or(-2.)
                .total_cmp(&a["score"].as_f64().unwrap_or(-2.))
        });
        hits.truncate(k);
        Ok(V::Array(hits))
    }
    async fn query(&self, scope: Option<String>, v: V) -> Result<V, String> {
        let start = Instant::now();
        REQUESTS.fetch_add(1, Ordering::Relaxed);
        let (send, recv) = oneshot::channel();
        let slot = if v["op"] == "search" && v["mode"] != "gpu" {
            ROTATE.fetch_add(1, Ordering::Relaxed) as usize % self.workers.len()
        } else {
            0
        };
        let result = if self.workers[slot].try_send((scope, v, send)).is_err() {
            Err("busy".into())
        } else {
            recv.await.unwrap_or(Err("worker stopped".into()))
        };
        MICROS.fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        if result.is_err() {
            FAILURES.fetch_add(1, Ordering::Relaxed);
        }
        result
    }
}
fn bearer(h: &HeaderMap) -> &str {
    h.get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
}
async fn rest(a: App, h: HeaderMap, mut v: V, op: &str) -> Response {
    if op == "search" && v.get("projects").is_some() {
        return match a.federated(&h, v).await {
            Ok(r) => Json(json!({"result":r})).into_response(),
            Err(c) => c.into_response(),
        };
    }
    let scope = match a.allow(&h, op).await {
        Ok(p) => p,
        Err(c) => return c.into_response(),
    };
    if !v.is_object() {
        return Code::BAD_REQUEST.into_response();
    }
    v["op"] = json!(op);
    match a.query(scope, v).await {
        Ok(r) => Json(json!({"result":r})).into_response(),
        Err(e) => (
            if e == "busy" {
                Code::SERVICE_UNAVAILABLE
            } else {
                Code::BAD_REQUEST
            },
            Json(json!({"error":e})),
        )
            .into_response(),
    }
}
async fn context(State(a): State<App>, h: HeaderMap) -> Result<Json<V>, Code> {
    if a.policy.is_none() {
        return Err(Code::FORBIDDEN);
    }
    let scope = a.allow(&h, "search").await?.ok_or(Code::FORBIDDEN)?;
    let rows = a
        .query(Some(scope.clone()), json!({"op":"git_context"}))
        .await
        .map_err(|_| Code::CONFLICT)?;
    if a.allow(&h, "search").await?.as_ref() != Some(&scope) {
        return Err(Code::FORBIDDEN);
    }
    Ok(Json(json!({"result":rows})))
}
async fn metrics(State(a): State<App>, h: HeaderMap) -> Response {
    if let Err(c) = a.allow(&h, "metrics").await {
        return c.into_response();
    }
    let mut s = String::new();
    for (name, val) in [
        ("requests", &REQUESTS),
        ("errors", &FAILURES),
        ("denied", &DENIED),
        ("duration_microseconds", &MICROS),
        ("gpu_hits", &HITS),
        ("gpu_loads", &LOADS),
    ] {
        s.push_str(&format!(
            "# TYPE ampere_{name}_total counter\nampere_{name}_total {}\n",
            val.load(Ordering::Relaxed)
        ));
    }
    ([("content-type", "text/plain; version=0.0.4")], s).into_response()
}
async fn mcp(State(a): State<App>, h: HeaderMap, Json(v): Json<V>) -> Response {
    if h.contains_key("origin") {
        return Code::FORBIDDEN.into_response();
    }
    let scope = match a.allow(&h, "search").await {
        Ok(p) => p,
        Err(c) => return c.into_response(),
    };
    let id = &v["id"];
    let err = |code: i32, msg: &str| {
        Json(json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":msg}})).into_response()
    };
    if v["jsonrpc"] != "2.0" {
        return err(-32600, "Invalid request");
    }
    let result = match v["method"].as_str() {
        Some("initialize") => {
            json!({"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"ampere-lab","version":env!("CARGO_PKG_VERSION")}})
        }
        Some("notifications/initialized") => return Code::ACCEPTED.into_response(),
        Some("ping") => json!({}),
        Some("tools/list") => {
            json!({"tools":[{"name":"vector_search","description":"Search normalized embeddings by cosine similarity","inputSchema":{"type":"object","anyOf":[{"required":["vector"]},{"required":["text"]}],"properties":{"projects":{"type":"array","items":{"type":"integer"}},"text":{"type":"string"},"vector":{"type":"array","items":{"type":"number"}},"mode":{"type":"string"},"filter":{"type":"object"},"k":{"type":"integer"},"ef":{"type":"integer"},"probes":{"type":"integer"}}}}]})
        }
        Some("tools/call") => {
            let mut args = v["params"]["arguments"].clone();
            if v["params"]["name"] != "vector_search" || !args.is_object() {
                return err(-32602, "Invalid tool arguments");
            }
            args["op"] = json!("search");
            let r = if args.get("projects").is_some() {
                match a.federated(&h, args).await {
                    Ok(r) => Ok(r),
                    Err(c) => return c.into_response(),
                }
            } else {
                a.query(scope, args).await
            };
            let (text, bad) = match r {
                Ok(r) => (r.to_string(), false),
                Err(e) => (e, true),
            };
            json!({"content":[{"type":"text","text":text}],"isError":bad})
        }
        _ => return err(-32601, "Method not found"),
    };
    Json(json!({"jsonrpc":"2.0","id":id,"result":result})).into_response()
}
fn from_pb(v: Value) -> V {
    match v.kind {
        Some(Kind::NumberValue(x)) => json!(x),
        Some(Kind::BoolValue(b)) => json!(b),
        Some(Kind::StringValue(s)) => json!(s),
        Some(Kind::ListValue(l)) => V::Array(l.values.into_iter().map(from_pb).collect()),
        Some(Kind::StructValue(o)) => {
            V::Object(o.fields.into_iter().map(|(k, v)| (k, from_pb(v))).collect())
        }
        _ => V::Null,
    }
}
fn to_pb(v: V) -> Value {
    Value {
        kind: Some(match v {
            V::Null => Kind::NullValue(0),
            V::Number(n) => Kind::NumberValue(n.as_f64().unwrap()),
            V::String(s) => Kind::StringValue(s),
            V::Bool(b) => Kind::BoolValue(b),
            V::Array(a) => Kind::ListValue(prost_types::ListValue {
                values: a.into_iter().map(to_pb).collect(),
            }),
            V::Object(o) => Kind::StructValue(Struct {
                fields: o.into_iter().map(|(k, v)| (k, to_pb(v))).collect(),
            }),
        }),
    }
}
#[tonic::async_trait]
impl Database for App {
    async fn execute(
        &self,
        req: tonic::Request<Struct>,
    ) -> Result<tonic::Response<Struct>, tonic::Status> {
        let headers = req.metadata().clone().into_headers();
        let v = from_pb(Value {
            kind: Some(Kind::StructValue(req.into_inner())),
        });
        if v["op"] == "search" && v.get("projects").is_some() {
            let result = self
                .federated(&headers, v)
                .await
                .map_err(|_| tonic::Status::permission_denied("federated request rejected"))?;
            return Ok(tonic::Response::new(Struct {
                fields: [("result".into(), to_pb(result))].into(),
            }));
        }
        let scope = self
            .allow(&headers, v["op"].as_str().unwrap_or(""))
            .await
            .map_err(|c| match c {
                Code::UNAUTHORIZED => tonic::Status::unauthenticated("token"),
                Code::FORBIDDEN => tonic::Status::permission_denied("role"),
                Code::SERVICE_UNAVAILABLE => tonic::Status::unavailable("issuer"),
                _ => tonic::Status::invalid_argument("operation"),
            })?;
        let result = self
            .query(scope, v)
            .await
            .map_err(tonic::Status::invalid_argument)?;
        Ok(tonic::Response::new(Struct {
            fields: [("result".into(), to_pb(result))].into(),
        }))
    }
}
#[tokio::main]
pub(super) async fn start() -> R<()> {
    let bind: IpAddr = env::var("AMPERE_BIND")
        .unwrap_or("127.0.0.1".into())
        .parse()?;
    let auth = match env::var("KEYCLOAK_ISSUER") {
        Ok(issuer) => {
            let url = reqwest::Url::parse(&issuer)?;
            if url.scheme() != "https"
                && !(url.scheme() == "http"
                    && url.host_str() == Some("127.0.0.1")
                    && bind.is_loopback())
            {
                return Err("HTTPS required".into());
            }
            let audience = env::var("KEYCLOAK_AUDIENCE")?;
            if audience.is_empty() {
                return Err("empty audience".into());
            }
            Some(Arc::new(Auth {
                issuer: issuer.trim_end_matches('/').into(),
                audience,
                keys: Mutex::new(None),
                client: reqwest::Client::builder()
                    .redirect(reqwest::redirect::Policy::none())
                    .timeout(Duration::from_secs(5))
                    .build()?,
            }))
        }
        _ if bind.is_loopback() && env::var("AMPERE_LOCAL").as_deref() == Ok("1") => None,
        _ => {
            return Err(
                "set KEYCLOAK_ISSUER and KEYCLOAK_AUDIENCE or AMPERE_LOCAL=1 on loopback".into(),
            )
        }
    };
    let path = env::var("AMPERE_DB").unwrap_or("ampere.sqlite".into());
    let count = env::var("AMPERE_WORKERS")
        .unwrap_or("1".into())
        .parse::<usize>()?;
    if !(1..=8).contains(&count) || path == ":memory:" && count != 1 {
        return Err("invalid worker count".into());
    }
    let policy = Policy::load(bind, auth.is_some())?;
    let mut workers = vec![];
    for _ in 0..count {
        let (tx, mut rx) = mpsc::channel::<Job>(16);
        let path = path.clone();
        let (ready, wait) = oneshot::channel();
        let scoped = policy.is_some();
        std::thread::spawn(move || {
            let mut current = None;
            if !scoped {
                match Engine::open(path.clone()) {
                    Ok(e) => current = Some((path.clone(), e)),
                    Err(e) => {
                        let _ = ready.send(Err(e.to_string()));
                        return;
                    }
                }
            }
            let _ = ready.send(Ok(()));
            while let Some((scope, v, reply)) = rx.blocking_recv() {
                let result = (|| -> R<V> {
                    let file = if scoped {
                        scope.ok_or("project required")?
                    } else {
                        path.clone()
                    };
                    if current.as_ref().is_none_or(|(name, _)| *name != file) {
                        drop(current.take());
                        current = Some((file.clone(), Engine::open(file)?));
                    }
                    current.as_mut().unwrap().1.run(v)
                })();
                let _ = reply.send(result.map_err(|e| e.to_string()));
            }
        });
        wait.await??;
        workers.push(tx);
    }
    let app = App {
        policy,
        workers: Arc::new(workers),
        auth,
    };
    let http = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route(
            "/stats",
            get(|State(a), h: HeaderMap| rest(a, h, json!({}), "stats")),
        )
        .route(
            "/embed",
            post(|State(a), h: HeaderMap, Json(v): Json<V>| rest(a, h, v, "embed")),
        )
        .route(
            "/graphify",
            post(|State(a), h: HeaderMap, Json(v): Json<V>| rest(a, h, v, "graphify")),
        )
        .route("/metrics", get(metrics))
        .route("/gitlab/context", get(context))
        .route("/gitlab/sync", post(sync::endpoint))
        .route("/mcp", post(mcp))
        .route(
            "/search",
            post(|State(a), h: HeaderMap, Json(v): Json<V>| rest(a, h, v, "search")),
        )
        .route(
            "/vectors",
            post(|State(a), h: HeaderMap, Json(v): Json<V>| rest(a, h, v, "upsert")),
        )
        .route(
            "/vectors/:id",
            delete(|State(a), h: HeaderMap, Path(id): Path<String>| {
                rest(a, h, json!({"id":id}), "delete")
            }),
        )
        .layer(DefaultBodyLimit::max(16 << 20))
        .with_state(app.clone());
    let listener = tokio::net::TcpListener::bind((bind, 8080)).await?;
    let rpc = tonic::transport::Server::builder()
        .add_service(DatabaseServer::new(app))
        .serve((bind, 50051).into());
    eprintln!("Ampere Lab REST/MCP {bind}:8080 gRPC {bind}:50051");
    tokio::select! {r=axum::serve(listener,http).into_future()=>r?,r=rpc=>r?}
    Ok(())
}
use std::future::IntoFuture;
