use ampere_lab::*;
use std::time::Instant;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n: usize = std::env::args().nth(1).unwrap_or("32768".into()).parse()?;
    if !(5..=524288).contains(&n) {
        return Err("Use 5 a 524288 vetores".into());
    }
    let d = 768;
    let mut seed = 42u32;
    let b: Vec<_> = (0..n * d)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 8388608. - 1.
        })
        .collect();
    let arg = |i, default: usize| {
        std::env::args()
            .nth(i)
            .unwrap_or(default.to_string())
            .parse::<usize>()
    };
    let batch = arg(3, 8)?;
    let queries = arg(4, 17)?;
    if !(1..=128).contains(&batch) || !(1..=4096).contains(&queries) {
        return Err("batch 1..128, queries 1..4096".into());
    }
    let q: Vec<_> = (0..queries)
        .flat_map(|i| {
            let j = (i + 2) % n;
            &b[j * d..(j + 1) * d]
        })
        .copied()
        .collect();
    #[cfg(feature = "gpu")]
    let mut index = {
        let start = Instant::now();
        let idx = GpuIndex::new(&b, d, batch.min(queries), arg(2, 0)?)?;
        println!("Setup + upload {:?}", start.elapsed());
        idx
    };
    for cos in [false, true] {
        let mut elapsed = std::time::Duration::ZERO;
        let mut done = 0;
        let mut validate = |offset: usize, scores: &[f32]| {
            let start = Instant::now();
            assert_eq!(offset, done);
            for row in scores.chunks_exact(n) {
                let x = &q[done * d..(done + 1) * d];
                if cos {
                    assert_eq!(top(row, 1), [(done + 2) % n]);
                }
                if done == 0 {
                    println!("cos={cos} top {:?}", top(row, 5));
                }
                if cfg!(feature = "gpu") {
                    for (a, &r) in cpu(x, &b, d, cos).into_iter().zip(row) {
                        assert!(
                            (a - r).abs() <= 1e-4 + 1e-5 * a.abs(),
                            "query {done}: {a} vs {r}"
                        );
                    }
                }
                done += 1;
            }
            elapsed += start.elapsed();
        };
        let t = Instant::now();
        #[cfg(feature = "gpu")]
        index.visit(&q, cos, &mut validate)?;
        #[cfg(not(feature = "gpu"))]
        for (i, chunk) in q.chunks(batch * d).enumerate() {
            validate(i * batch, &cpu(chunk, &b, d, cos));
        }
        assert_eq!(done, queries);
        println!(
            "{} {done} queries {:?} excluding validation | OK",
            if cfg!(feature = "gpu") { "CUDA" } else { "CPU" },
            t.elapsed() - elapsed
        );
    }
    Ok(())
}
