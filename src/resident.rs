use super::{capacity, LabResult};
use cudarc::{driver::*, nvrtc::*};
use std::sync::Arc;
/// Immutable database, reusable scratch space. One stream, synchronous calls.
pub struct GpuIndex {
    dev: Arc<CudaDevice>,
    base: CudaSlice<f32>,
    input: CudaSlice<f32>,
    output: CudaSlice<f32>,
    host: Vec<f32>,
    d: usize,
    n: usize,
    cap: usize,
}
impl GpuIndex {
    pub fn new(base: &[f32], d: usize, wanted: usize, id: usize) -> LabResult<Self> {
        capacity(base.len(), d, wanted, usize::MAX)?;
        let dev = CudaDevice::new(id)?;
        let ptx = compile_ptx_with_opts(
            include_str!("search.cu"),
            CompileOptions {
                arch: Some("compute_86"),
                ..Default::default()
            },
        )?;
        dev.load_ptx(ptx, "lab", &["scores"])?;
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        let cap = capacity(base.len(), d, wanted, free)?;
        let n = base.len() / d;
        println!("{} | free {} MiB | batch {cap}", dev.name()?, free >> 20);
        let mut host = Vec::new();
        host.try_reserve_exact(n * cap)?;
        host.resize(n * cap, 0.);
        Ok(Self {
            base: dev.htod_sync_copy(base)?,
            input: dev.alloc_zeros(d * cap)?,
            output: dev.alloc_zeros(n * cap)?,
            dev,
            host,
            d,
            n,
            cap,
        })
    }
    pub fn batch_size(&self) -> usize {
        self.cap
    }
    /// Call sink with the starting query index and a row-major block of scores.
    pub fn visit(
        &mut self,
        q: &[f32],
        cos: bool,
        mut sink: impl FnMut(usize, &[f32]),
    ) -> LabResult<()> {
        if q.len() % self.d != 0 {
            return Err("incomplete query".into());
        }
        for (i, chunk) in q.chunks(self.cap * self.d).enumerate() {
            let count = chunk.len() / self.d * self.n;
            let mut input = self.input.slice_mut(..chunk.len());
            self.dev.htod_sync_copy_into(chunk, &mut input)?;
            let cfg = LaunchConfig {
                grid_dim: (count as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let kernel = self.dev.get_func("lab", "scores").ok_or("missing scores")?;
            // SAFETY: capacity bounds all offsets to i32. One 256-thread block per
            // valid pair writes a unique output. Readback synchronizes before reuse.
            unsafe {
                kernel.launch(
                    cfg,
                    (
                        &self.input,
                        &self.base,
                        &mut self.output,
                        self.n as i32,
                        self.d as i32,
                        cos as i32,
                    ),
                )?;
            }
            self.dev
                .dtoh_sync_copy_into(&self.output.slice(..count), &mut self.host[..count])?;
            sink(i * self.cap, &self.host[..count]);
        }
        Ok(())
    }
}
#[test]
#[ignore = "requires CUDA GPU"]
fn reuse() {
    let b = [1., 0., 0., 1., 0., 0.];
    let mut index = GpuIndex::new(&b, 2, 2, 0).unwrap();
    for cos in [true, false, true] {
        let mut out = vec![];
        index
            .visit(&b, cos, |offset, x| {
                assert_eq!(offset * 3, out.len());
                out.extend_from_slice(x)
            })
            .unwrap();
        assert_eq!(out, super::cpu(&b, &b, 2, cos));
    }
}
