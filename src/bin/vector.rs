//! One JSON request and response per line. SQLite is authoritative.
use ampere_lab::LabResult as R;
use rusqlite::{params, Connection};
use serde_json::{json, Value as V};
use std::io::{self, BufRead};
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
struct Row {
    id: String,
    x: Vec32,
    meta: V,
    code: Vec<u8>,
}
struct Index {
    version: i64,
    #[cfg(feature = "gpu")]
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

    fn build(mut rows: Vec<Row>, version: i64) -> R<Self> {
        let n = rows.len();
        if n == 0 {
            return Ok(Self {
                version,
                #[cfg(feature = "gpu")]
                gpu: None,
                rows,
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
        Ok(Self {
            version,
            #[cfg(feature = "gpu")]
            gpu: None,
            rows,
            centers,
            lists,
            books,
            width,
        })
    }
    fn search(&mut self, v: &V) -> R<V> {
        let q = vector(&v["vector"])?;
        let k = number(v, "k", 5, 100)?;
        let probes = number(v, "probes", 4, 64)?;
        let mode = v
            .get("mode")
            .map_or(Some("ivf"), V::as_str)
            .ok_or("invalid mode")?;
        if !matches!(mode, "flat" | "ivf" | "pq" | "rerank" | "gpu") {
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
        if mode != "flat" {
            order.truncate(probes)
        }
        let mut lut = vec![];
        if matches!(mode, "pq" | "rerank") {
            for (part, book) in q.chunks(self.width).zip(&self.books) {
                lut.push(book.iter().map(|c| dot(part, c)).collect::<Vec<_>>())
            }
        }
        let candidates: Vec<_> = order
            .iter()
            .flat_map(|&(_, j)| self.lists[j].iter().copied())
            .filter(|&i| {
                filter
                    .iter()
                    .all(|(key, val)| self.rows[i].meta.get(key) == Some(val))
            })
            // One extra row detects an oversized GPU request without collecting the rest.
            .take(if mode == "gpu" { 2_000_001 } else { usize::MAX })
            .collect();
        let mut scores: Vec<(usize, f32)> = vec![];
        if mode == "gpu" {
            #[cfg(not(feature = "gpu"))]
            return Err("build vector with --features gpu".into());
            #[cfg(feature = "gpu")]
            if !candidates.is_empty() {
                if candidates.len() > 2_000_000 || k.min(candidates.len()) > 32 {
                    return Err("GPU supports up to 2M candidates and 32 winners".into());
                }
                if self.gpu.is_none() {
                    self.gpu = Some(ampere_lab::tensor::PagedTensorIndex::new(
                        self.rows.len(),
                        q.len(),
                        0,
                    )?);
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
fn execute(db: &mut Connection, cache: &mut Option<Index>, v: V) -> R<V> {
    match v["op"].as_str() {
        Some("upsert") => {
            let items = v["items"].as_array().ok_or("missing items")?;
            let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let mut dim = tx.query_row("select min(dim) from embeddings", [], |r| {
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
                tx.execute(
                    "insert or replace into embeddings values(?,?,?)",
                    params![id, x.len(), row.to_string()],
                )?;
            }
            tx.commit()?;
            if !items.is_empty() {
                *cache = None;
            }
            Ok(json!(items.len()))
        }
        Some("delete") => {
            let n = db.execute(
                "delete from embeddings where id=?",
                [v["id"].as_str().ok_or("missing id")?],
            )?;
            if n > 0 {
                *cache = None;
            }
            Ok(json!(n))
        }
        Some("search") => {
            // Read the version and rows in the same SQLite snapshot.
            let tx = db.transaction()?;
            let version = tx.query_row("pragma data_version", [], |r| r.get(0))?;
            if cache.as_ref().map(|index| index.version) != Some(version) {
                *cache = None;
                let rows = Index::read_rows(&tx)?;
                tx.commit()?;
                *cache = Some(Index::build(rows, version)?);
            } else {
                tx.commit()?;
            }
            cache.as_mut().unwrap().search(&v)
        }
        Some("export") => {
            let mut stmt = db.prepare("select body from embeddings order by id")?;
            let mut rows = stmt.query([])?;
            let mut out = vec![];
            while let Some(r) = rows.next()? {
                out.push(serde_json::from_str::<V>(&r.get::<_, String>(0)?)?)
            }
            Ok(V::Array(out))
        }
        _ => Err("unknown operation".into()),
    }
}
fn main() -> R<()> {
    let mut db = Connection::open(std::env::args().nth(1).unwrap_or("ampere.sqlite".into()))?;
    db.execute_batch("create table if not exists embeddings(id text primary key,dim integer not null,body text not null);")?;
    let mut cache = None;
    for line in io::stdin().lock().lines() {
        let result = serde_json::from_str(&line?)
            .map_err(Into::into)
            .and_then(|v| execute(&mut db, &mut cache, v));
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
