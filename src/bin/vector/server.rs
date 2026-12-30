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
type Job = (V, oneshot::Sender<Result<V, String>>);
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
    workers: Arc<Vec<mpsc::Sender<Job>>>,
    auth: Option<Arc<Auth>>,
}
impl Auth {
    async fn check(&self, bearer: &str, role: &str) -> Result<(), Code> {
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
        Ok(())
    }
}
impl App {
    async fn allow(&self, b: &str, op: &str) -> Result<(), Code> {
        let role = match op {
            "search" => "ampere-read",
            "metrics" => "ampere-metrics",
            "upsert" | "delete" => "ampere-write",
            _ => return Err(Code::BAD_REQUEST),
        };
        if let Some(a) = &self.auth {
            if let Err(e) = a.check(b, role).await {
                DENIED.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        }
        Ok(())
    }
    async fn query(&self, v: V) -> Result<V, String> {
        let start = Instant::now();
        REQUESTS.fetch_add(1, Ordering::Relaxed);
        let (send, recv) = oneshot::channel();
        let slot = if v["op"] == "search" && v["mode"] != "gpu" {
            ROTATE.fetch_add(1, Ordering::Relaxed) as usize % self.workers.len()
        } else {
            0
        };
        let result = if self.workers[slot].try_send((v, send)).is_err() {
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
    if let Err(c) = a.allow(bearer(&h), op).await {
        return c.into_response();
    }
    if !v.is_object() {
        return Code::BAD_REQUEST.into_response();
    }
    v["op"] = json!(op);
    match a.query(v).await {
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
async fn metrics(State(a): State<App>, h: HeaderMap) -> Response {
    if let Err(c) = a.allow(bearer(&h), "metrics").await {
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
    if let Err(c) = a.allow(bearer(&h), "search").await {
        return c.into_response();
    }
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
            json!({"tools":[{"name":"vector_search","description":"Search normalized embeddings by cosine similarity","inputSchema":{"type":"object","required":["vector"],"properties":{"vector":{"type":"array","items":{"type":"number"}},"mode":{"type":"string"},"filter":{"type":"object"},"k":{"type":"integer"},"ef":{"type":"integer"},"probes":{"type":"integer"}}}}]})
        }
        Some("tools/call") => {
            let mut args = v["params"]["arguments"].clone();
            if v["params"]["name"] != "vector_search" || !args.is_object() {
                return err(-32602, "Invalid tool arguments");
            }
            args["op"] = json!("search");
            let (text, bad) = match a.query(args).await {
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
        let token = req
            .metadata()
            .get("authorization")
            .and_then(|x| x.to_str().ok())
            .unwrap_or("")
            .to_owned();
        let v = from_pb(Value {
            kind: Some(Kind::StructValue(req.into_inner())),
        });
        self.allow(&token, v["op"].as_str().unwrap_or(""))
            .await
            .map_err(|c| match c {
                Code::UNAUTHORIZED => tonic::Status::unauthenticated("token"),
                Code::FORBIDDEN => tonic::Status::permission_denied("role"),
                Code::SERVICE_UNAVAILABLE => tonic::Status::unavailable("issuer"),
                _ => tonic::Status::invalid_argument("operation"),
            })?;
        let result = self
            .query(v)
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
    let mut workers = vec![];
    for _ in 0..count {
        let (tx, mut rx) = mpsc::channel::<Job>(16);
        let path = path.clone();
        let (ready, wait) = oneshot::channel();
        std::thread::spawn(move || {
            let mut engine = match Engine::open(path) {
                Ok(e) => e,
                Err(e) => {
                    let _ = ready.send(Err(e.to_string()));
                    return;
                }
            };
            let _ = ready.send(Ok(()));
            while let Some((v, reply)) = rx.blocking_recv() {
                let _ = reply.send(engine.run(v).map_err(|e| e.to_string()));
            }
        });
        wait.await??;
        workers.push(tx);
    }
    let app = App {
        workers: Arc::new(workers),
        auth,
    };
    let http = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/metrics", get(metrics))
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
