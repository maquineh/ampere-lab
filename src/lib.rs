//! Row-major A × Bᵀ or pairwise cosine. Inputs should be bounded embeddings.
fn shape(a: &[f32], b: &[f32], d: usize) -> usize {
    assert!(d > 0 && !a.is_empty() && !b.is_empty());
    assert_eq!((a.len() % d, b.len() % d), (0, 0));
    let count = (a.len() / d).checked_mul(b.len() / d).unwrap();
    assert!(count.max(a.len()).max(b.len()) <= i32::MAX as usize);
    count
}
pub fn cpu(a: &[f32], b: &[f32], d: usize, cos: bool) -> Vec<f32> {
    let mut out = Vec::with_capacity(shape(a, b, d));
    for x in a.chunks_exact(d) {
        for y in b.chunks_exact(d) {
            let (mut p, mut u, mut v) = (0., 0., 0.);
            for (&r, &s) in x.iter().zip(y) {
                p += r * s;
                if cos {
                    u += r * r;
                    v += s * s;
                }
            }
            out.push(if !cos {
                p
            } else if u * v > 0. {
                p / (u * v).sqrt()
            } else {
                0.
            });
        }
    }
    out
}
pub fn top(scores: &[f32], k: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..scores.len()).collect();
    let order = |&i: &usize, &j: &usize| scores[j].total_cmp(&scores[i]).then(i.cmp(&j));
    if k < ids.len() {
        ids.select_nth_unstable_by(k, order);
        ids.truncate(k);
    }
    ids.sort_by(order);
    ids
}
#[cfg(feature = "gpu")]
pub fn gpu(
    a: &[f32],
    b: &[f32],
    d: usize,
    cos: bool,
    device: usize,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut index = GpuIndex::new(b, d, 8, device)?;
    let mut output = Vec::with_capacity(shape(a, b, d));
    index.visit(a, cos, |_, scores| output.extend_from_slice(scores))?;
    Ok(output)
}
#[cfg(feature = "gpu")]
mod resident;
#[cfg(feature = "gpu")]
pub use resident::GpuIndex;

pub type LabResult<T> = Result<T, Box<dyn std::error::Error>>;
/// FP32 base + input and output buffers. Keep 1 GiB free and cap allocations at 8 GiB.
pub fn capacity(len: usize, d: usize, wanted: usize, free: usize) -> LabResult<usize> {
    if d == 0 || len == 0 || len > i32::MAX as usize || len % d != 0 || wanted == 0 {
        return Err("invalid shape or batch".into());
    }
    let n = len / d;
    let budget = free.saturating_sub(1 << 30).min(8usize << 30) / 4;
    let cap = (budget.saturating_sub(len) / (d + n))
        .min(i32::MAX as usize / d.max(n))
        .min(wanted);
    if cap == 0 {
        return Err("insufficient VRAM for base and one query".into());
    }
    Ok(cap)
}
#[test]
fn budget() {
    let reserve = 1 << 30;
    assert_eq!(capacity(12, 3, 9, reserve + 4 * (12 + 14)).unwrap(), 2);
    assert!(capacity(12, 3, 1, reserve + 4 * 18).is_err());
    assert!(capacity(13, 3, 1, usize::MAX).is_err());
    assert!(capacity(12, 3, 0, usize::MAX).is_err());
}
#[test]
fn matrix() {
    assert_eq!(
        cpu(&[1., 2., 3., 4.], &[2., 1., 0., 1.], 2, false),
        [4., 2., 10., 4.]
    );
}
#[test]
fn cosine() {
    assert_eq!(
        cpu(&[2., 0.], &[1., 0., -1., 0., 0., 0., 0., 2.], 2, true),
        [1., -1., 0., 0.]
    );
}
#[test]
fn rank() {
    assert_eq!(top(&[0., 1., 1., -2.], 2), [1, 2]);
}
#[test]
#[should_panic]
fn invalid() {
    cpu(&[0.], &[1., 2.], 2, true);
}
#[cfg(all(test, feature = "gpu"))]
#[test]
fn compile_ampere() {
    use cudarc::nvrtc::*;
    let p = compile_ptx_with_opts(
        include_str!("search.cu"),
        CompileOptions {
            arch: Some("compute_86"),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(p.to_src().contains(".entry scores"));
}

#[cfg(feature = "gpu")]
pub mod tensor;

/// Convert finite rows to unit length before rounding to binary16.
/// Zero rows stay zero. f64 avoids overflow when squaring large f32 values.
pub fn pack(rows: &[f32], d: usize) -> LabResult<Vec<u16>> {
    if d == 0 || rows.is_empty() || rows.len() % d != 0 {
        return Err("invalid rows".into());
    }
    let mut packed = Vec::with_capacity(rows.len());
    for row in rows.chunks_exact(d) {
        let norm = row
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() {
            return Err("non-finite embedding".into());
        }
        packed.extend(row.iter().map(|&x| {
            half::f16::from_f64(if norm == 0. { 0. } else { x as f64 / norm }).to_bits()
        }));
    }
    Ok(packed)
}
#[test]
fn packing() {
    assert_eq!(pack(&[3., 4., 0., 0.], 2).unwrap(), [0x38cd, 0x3a66, 0, 0]);
    assert!(pack(&[f32::NAN], 1).is_err());
    assert!(pack(&[1.], 2).is_err());
}
pub mod client;
