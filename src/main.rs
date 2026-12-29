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
    let a = &b[2 * d..3 * d];
    println!("{n} x {d} FP32 | base {:.2} MiB", b.len() as f64 / 262144.);
    for cos in [false, true] {
        let start = Instant::now();
        let reference = cpu(a, &b, d, cos);
        println!(
            "{} CPU 1 thread {:?} | top 5 {:?}",
            if cos { "Cosseno" } else { "A x Bt" },
            start.elapsed(),
            top(&reference, 5)
        );
        if cos {
            assert_eq!(top(&reference, 1), [2]);
        }
        #[cfg(feature = "gpu")]
        {
            let id = std::env::args().nth(2).unwrap_or("0".into()).parse()?;
            let start = Instant::now();
            let result = gpu(a, &b, d, cos, id)?;
            let elapsed = start.elapsed();
            let mut max = 0f32;
            for (&x, &y) in reference.iter().zip(&result) {
                let delta = (x - y).abs();
                if !delta.is_finite() || delta > 1e-4 + 1e-5 * x.abs() {
                    return Err(format!("Divergencia CPU {x} GPU {y}").into());
                }
                max = max.max(delta);
            }
            if cos {
                assert_eq!(top(&result, 1), [2]);
            }
            println!(
                "CUDA {id} total {:?} | top 5 {:?} | erro max {max:e} | OK",
                elapsed,
                top(&result, 5)
            );
        }
    }
    Ok(())
}
