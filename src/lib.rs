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
    use cudarc::{driver::*, nvrtc::*};
    let count = shape(a, b, d);
    let dev = CudaDevice::new(device)?;
    println!("CUDA {} | {}", device, dev.name()?);
    let ptx = compile_ptx_with_opts(
        include_str!("search.cu"),
        CompileOptions {
            arch: Some("compute_86"),
            ..Default::default()
        },
    )?;
    dev.load_ptx(ptx, "lab", &["scores"])?;
    let f = dev.get_func("lab", "scores").ok_or("kernel ausente")?;
    let x = dev.htod_sync_copy(a)?;
    let y = dev.htod_sync_copy(b)?;
    let mut out = dev.alloc_zeros::<f32>(count)?;
    let cfg = LaunchConfig {
        grid_dim: (count as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: shape bounds all row offsets and grid size. Each block writes one distinct element.
    unsafe {
        f.launch(
            cfg,
            (&x, &y, &mut out, (b.len() / d) as i32, d as i32, cos as i32),
        )?;
    }
    Ok(dev.dtoh_sync_copy(&out)?)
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
