use ampere_lab::{cpu, tensor::TensorIndex, top, LabResult};
use std::time::Instant;
fn main() -> LabResult<()> {
    let arg = |i, default: usize| {
        std::env::args()
            .nth(i)
            .unwrap_or(default.to_string())
            .parse::<usize>()
    };
    let (n, id, b, m, k, rounds) = (
        arg(1, 32768)?,
        arg(2, 0)?,
        arg(3, 32)?,
        arg(4, 129)?,
        arg(5, 10)?,
        arg(6, 20)?,
    );
    if !(32..=1_000_000).contains(&n)
        || !(1..=128).contains(&b)
        || !(1..=4096).contains(&m)
        || !(1..=32).contains(&k)
        || !(1..=10000).contains(&rounds)
    {
        return Err("invalid arguments; see README".into());
    }
    let d = 768;
    let mut seed = 42u32;
    let mut generate = |count: usize| {
        (0..count * d)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608. - 1.
            })
            .collect::<Vec<_>>()
    };
    let base = generate(n);
    let mut q = generate(m);
    q[..d].copy_from_slice(&base[..d]);
    println!("GPU {id} | N={n} D={d} queries={m} K={k} rounds={rounds}");
    let start = Instant::now();
    let mut index = TensorIndex::new(&base, d, k, b, id)?;
    println!(
        "setup including packing, JIT and upload {:?}",
        start.elapsed()
    );
    let r = index.search(&q)?;
    if r.len() != m * k || r[0].0 != 0 {
        return Err("self-match or shape failed".into());
    }
    let samples = m.min(8);
    let mut hits = 0;
    let mut max_error = 0f32;
    for (i, row) in r.chunks_exact(k).enumerate() {
        for (j, &(idx, s)) in row.iter().enumerate() {
            if idx >= n
                || !s.is_finite()
                || row[..j]
                    .iter()
                    .any(|&(p, v)| p == idx || v < s || (v == s && p > idx))
            {
                return Err("invalid top-k".into());
            }
        }
        if i < samples {
            let scores = cpu(&q[i * d..(i + 1) * d], &base, d, true);
            let reference = top(&scores, k);
            for &(idx, s) in row {
                hits += usize::from(reference.contains(&idx));
                max_error = max_error.max((scores[idx] - s).abs());
            }
        }
    }
    println!(
        "FP32 reference on {samples} queries | recall@{k} {:.4} | max abs error {max_error:.6}",
        hits as f64 / (samples * k) as f64
    );
    if max_error > 0.005 {
        return Err("excessive score drift".into());
    }
    for _ in 0..2 {
        index.search(&q)?;
    }
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        let result = index.search(&q)?;
        times.push(t.elapsed().as_secs_f64());
        std::hint::black_box(result);
    }
    times.sort_by(f64::total_cmp);
    let ms = |pct: usize| 1000. * times[(rounds * pct).div_ceil(100) - 1];
    println!(
        "QPS {:.2} | latency per {m} queries p50 {:.3} ms p95 {:.3} ms",
        (m * rounds) as f64 / times.iter().sum::<f64>(),
        ms(50),
        ms(95)
    );
    Ok(())
}
