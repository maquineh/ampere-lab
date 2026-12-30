use super::*;
use std::collections::{HashMap, HashSet};

fn words(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|x| !x.is_empty())
        .map(str::to_lowercase)
}
fn content(v: &V) -> R<&str> {
    let text = v["text"].as_str().ok_or("text required")?;
    if text.len() > 65536 || words(text).next().is_none() {
        return Err("empty or oversized text".into());
    }
    Ok(text)
}
// Deterministic signed feature hashing of words and character trigrams.
fn feature(x: &mut [f32], s: &str, weight: f32) {
    let h = s
        .bytes()
        .fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619));
    x[h as usize % x.len()] += if h >> 31 == 0 { weight } else { -weight };
}
// Optional local word2vec text file, one vocabulary per process.
struct Vocabulary {
    d: usize,
    values: HashMap<String, Vec32>,
}
static MODEL: std::sync::OnceLock<Vocabulary> = std::sync::OnceLock::new();
impl Vocabulary {
    fn load(mut reader: impl BufRead) -> R<Self> {
        let mut header = String::new();
        reader.read_line(&mut header)?;
        let dims = header
            .split_whitespace()
            .map(str::parse::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        if dims.len() != 2 || !(1..=8192).contains(&dims[1]) {
            return Err("invalid .vec header".into());
        }
        let mut values = HashMap::new();
        for line in reader.lines() {
            let line = line?;
            let mut parts = line.split_whitespace();
            let word = parts.next().ok_or("empty model line")?.to_lowercase();
            let v = parts
                .map(str::parse::<f32>)
                .collect::<Result<Vec<_>, _>>()?;
            if v.len() != dims[1] || v.iter().any(|x| !x.is_finite()) {
                return Err("invalid word vector".into());
            }
            values.insert(word, v);
        }
        if values.is_empty() {
            return Err("empty .vec".into());
        }
        Ok(Self { d: dims[1], values })
    }
    fn encode(&self, s: &str) -> R<Vec32> {
        let mut x = vec![0.; self.d];
        for w in words(s) {
            if let Some(row) = self.values.get(&w) {
                for (j, val) in x.iter_mut().zip(row) {
                    *j += val
                }
            }
        }
        vector(&json!(x)).map_err(|_| "no usable terms in local vocabulary".into())
    }
}
static PROFILE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
pub(super) fn profile() -> &'static str {
    PROFILE.get().map(String::as_str).unwrap_or("hash384-v1")
}
fn fingerprint(file: &str) -> R<String> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    io::copy(&mut std::fs::File::open(file)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}
pub(super) fn init() -> R<()> {
    let device = std::env::var("AMPERE_ONNX_DEVICE").unwrap_or("cpu".into());
    if !matches!(device.as_str(), "cpu" | "cuda") {
        return Err("invalid ONNX device".into());
    }
    if let Ok(file) = std::env::var("AMPERE_ONNX_MODEL") {
        if std::env::var_os("AMPERE_WORD_VECTORS").is_some() {
            return Err("select one model".into());
        }
        let tokenizer = std::env::var("AMPERE_TOKENIZER")?;
        PROFILE
            .set(format!(
                "onnx-mean128-v1:{}:{}",
                fingerprint(&file)?,
                fingerprint(&tokenizer)?
            ))
            .unwrap();
        #[cfg(feature = "neural")]
        return neural::init(&file, &tokenizer, device == "cuda");
        #[cfg(not(feature = "neural"))]
        return Err("build with --features neural".into());
    }
    if device == "cuda" || std::env::var_os("AMPERE_TOKENIZER").is_some() {
        return Err("missing AMPERE_ONNX_MODEL".into());
    }

    if let Some(file) = std::env::var_os("AMPERE_WORD_VECTORS") {
        PROFILE
            .set(fingerprint(file.to_str().ok_or("path")?)?)
            .unwrap();
        let model = Vocabulary::load(io::BufReader::new(std::fs::File::open(file)?))?;
        MODEL.set(model).map_err(|_| "model already loaded")?;
    }
    Ok(())
}
pub(super) fn embed(text: &str) -> R<Vec32> {
    #[cfg(feature = "neural")]
    if let Some(x) = neural::encode(text)? {
        return Ok(x);
    }
    if let Some(model) = MODEL.get() {
        return model.encode(text);
    }
    let mut x = vec![0.; 384];
    for w in words(text) {
        feature(&mut x, &w, 1.);
        let chars: Vec<_> = w.chars().collect();
        for g in chars.windows(3) {
            feature(&mut x, &g.iter().collect::<String>(), 0.25);
        }
    }
    vector(&json!(x))
}
fn id(v: &V) -> R<String> {
    match v {
        V::String(x) if !x.is_empty() && x.len() <= 512 => Ok(x.clone()),
        V::Number(n) => Ok(n.to_string()),
        _ => Err("invalid graph node ID".into()),
    }
}
fn graph(v: &V) -> R<V> {
    let nodes = v["nodes"].as_array().ok_or("missing nodes")?;
    let links = v
        .get("links")
        .or_else(|| v.get("edges"))
        .and_then(V::as_array)
        .ok_or("missing links")?;
    let mut neighbors = HashMap::new();
    for n in nodes {
        if neighbors.insert(id(&n["id"])?, Vec::<V>::new()).is_some() {
            return Err("duplicate graph ID".into());
        }
    }
    for e in links {
        let a = id(&e["source"])?;
        let b = id(&e["target"])?;
        if !neighbors.contains_key(&b) {
            return Err("unknown target".into());
        }
        neighbors
            .get_mut(&a)
            .ok_or("unknown source")?
            .push(json!({"target":b,"relation":e["relation"]}));
    }
    let mut items = vec![];
    for n in nodes {
        let key = id(&n["id"])?;
        let label = n["label"].as_str().unwrap_or(&key);
        let text = format!(
            "{} {} {}",
            label,
            n["source_file"].as_str().unwrap_or(""),
            n["description"].as_str().unwrap_or("")
        );
        items.push(json!({"id":format!("graph:{key}"),"text":text,"metadata":{"label":label,"source_file":n["source_file"],"links":neighbors.remove(&key),"kind":"graphify"}}));
    }
    Ok(json!({"op":"upsert","items":items}))
}
pub(super) fn prepare(mut v: V) -> R<V> {
    if v["op"] == "graphify" {
        v = graph(&v)?
    }
    match v["op"].as_str() {
        Some("upsert") => {
            let items = v["items"].as_array_mut().ok_or("missing items")?;
            if items.len() > 10000 {
                return Err("batch exceeds 10000".into());
            }
            for item in items {
                if item.get("text").is_some() {
                    let s = content(item)?.to_owned();
                    if item.get("vector").is_none() {
                        item["vector"] = json!(embed(&s)?);
                    }
                    if item.get("metadata").is_none() {
                        item["metadata"] = json!({})
                    }
                    if !item["metadata"].is_object() {
                        return Err("invalid metadata".into());
                    }
                    item["metadata"]["text"] = json!(s);
                }
            }
        }
        Some("search") if v.get("text").is_some() => {
            let s = content(&v)?;
            if words(s).count() > 128 {
                return Err("max 128 query words".into());
            }
            if v.get("vector").is_none() {
                v["vector"] = json!(embed(s)?);
            }
            if v.get("mode").is_none() {
                v["mode"] = json!("hybrid")
            }
        }
        _ => {}
    }
    Ok(v)
}
// BM25 over filtered rows, followed by reciprocal rank fusion with cosine.
pub(super) fn fuse(rows: &[Row], query: &str, scores: &mut [(usize, f32)]) {
    if scores.is_empty() {
        return;
    }
    let terms: HashSet<_> = words(query).collect();
    let mut df = HashMap::new();
    let mut total = 0;
    let mut docs = vec![];
    for &(i, _) in scores.iter() {
        let mut tf = HashMap::new();
        let mut len = 0;
        for term in words(rows[i].meta["text"].as_str().unwrap_or("")) {
            len += 1;
            if terms.contains(&term) {
                *tf.entry(term).or_insert(0usize) += 1
            }
        }
        for t in tf.keys() {
            *df.entry(t.clone()).or_insert(0usize) += 1
        }
        total += len;
        docs.push((i, len, tf));
    }
    let n = scores.len() as f32;
    let avg = total.max(1) as f32 / n;
    let mut lex = vec![];
    for (i, len, tf) in docs {
        let mut sum = 0.;
        for (t, f) in tf {
            let freq = f as f32;
            sum += ((n + 1.) / (df[&t] as f32 + 0.5)).ln() * freq * 2.2
                / (freq + 1.2 * (0.25 + 0.75 * len as f32 / avg));
        }
        if sum > 0. {
            lex.push((i, sum))
        }
    }
    let order = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    scores.sort_by(order);
    lex.sort_by(order);
    let mut bonus = vec![0.; rows.len()];
    for (rank, (i, _)) in lex.into_iter().enumerate() {
        bonus[i] = 1. / (61. + rank as f32)
    }
    for (rank, (i, s)) in scores.iter_mut().enumerate() {
        *s = 1. / (61. + rank as f32) + bonus[*i]
    }
}

#[test]
fn local_model() -> R<()> {
    let v = Vocabulary::load(&b"3 2\ncar 1 0\nauto 1 0\ndb 0 1\n"[..])?;
    assert_eq!(v.encode("car")?, v.encode("Auto")?);
    assert!(v.encode("unknown").is_err());
    Ok(())
}
#[test]
fn bad_graph() {
    assert!(
        graph(&json!({"nodes":[{"id":"a"}],"links":[{"source":"a","target":"ghost"}]})).is_err()
    )
}
