//! Resident normalized FP16 cosine index. Two independent streams per wave.
use super::{pack, LabResult};
use cudarc::{
    cublas::{self, sys::*, CudaBlas},
    driver::*,
    nvrtc::*,
};
use std::sync::Arc;
struct Lane {
    blas: CudaBlas,
    stream: CudaStream,
    q: CudaSlice<u16>,
    scores: CudaSlice<f32>,
    tmp: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    values: CudaSlice<f32>,
    winners: CudaSlice<i32>,
}
pub struct TensorIndex {
    lanes: Vec<Lane>,
    dev: Arc<CudaDevice>,
    base: CudaSlice<u16>,
    mask: CudaSlice<u8>,
    n: usize,
    d: usize,
    k: usize,
    batch: usize,
    tiles: usize,
}
fn plan(n: usize, d: usize, k: usize, b: usize, free: usize) -> LabResult<usize> {
    if !(1..=2_000_000).contains(&n)
        || !(1..=8192).contains(&d)
        || d % 8 != 0
        || !(1..=32.min(n)).contains(&k)
        || !(1..=128).contains(&b)
    {
        return Err(
            "expected 1..2M rows, dimension 8..8192 divisible by 8, k 1..min(32,n), batch 1..128"
                .into(),
        );
    }
    let budget = free.saturating_sub(1 << 30).min(8usize << 30);
    let per = 2 * d + 4 * n + 8 * k * (1 + n.div_ceil(2048));
    let cap = b.min(budget.saturating_sub(2 * n * d + n) / (2 * per));
    if cap == 0 {
        return Err("insufficient VRAM including 1 GiB margin".into());
    }
    Ok(cap)
}
fn kernel() -> Result<Ptx, CompileError> {
    compile_ptx_with_opts(
        include_str!("rank.cu"),
        CompileOptions {
            arch: Some("compute_86"),
            ..Default::default()
        },
    )
}
impl TensorIndex {
    pub fn new(data: &[f32], d: usize, k: usize, batch: usize, id: usize) -> LabResult<Self> {
        if d == 0 || data.len() % d != 0 {
            return Err("invalid shape".into());
        }
        let n = data.len() / d;
        plan(n, d, k, batch, usize::MAX)?;
        let dev = CudaDevice::new_with_stream(id)?;
        dev.load_ptx(kernel()?, "rank", &["rank_rows"])?;
        let handles = [CudaBlas::new(dev.clone())?, CudaBlas::new(dev.clone())?];
        let batch = plan(n, d, k, batch, cudarc::driver::result::mem_get_info()?.0)?;
        let tiles = n.div_ceil(2048);
        let base = dev.htod_sync_copy(&pack(data, d)?)?;
        let mut lanes = Vec::new();
        for blas in handles {
            let stream = dev.fork_default_stream()?;
            // SAFETY: every handle owns one lane and is destroyed before its stream.
            unsafe {
                blas.set_stream(Some(&stream))?;
            }
            lanes.push(Lane {
                blas,
                stream,
                q: dev.alloc_zeros(batch * d)?,
                scores: dev.alloc_zeros(batch * n)?,
                tmp: dev.alloc_zeros(batch * k * tiles)?,
                ids: dev.alloc_zeros(batch * k * tiles)?,
                values: dev.alloc_zeros(batch * k)?,
                winners: dev.alloc_zeros(batch * k)?,
            });
        }
        dev.synchronize()?;
        eprintln!(
            "{} | FP16 base {:.2} MiB | batch {batch} | 2 streams",
            dev.name()?,
            n as f64 * d as f64 / 524288.
        );
        Ok(Self {
            mask: dev.alloc_zeros(n)?,
            lanes,
            dev,
            base,
            n,
            d,
            k,
            batch,
            tiles,
        })
    }
    /// Flat query-major (row id, approximate cosine) results, k entries per query.
    pub fn search(&mut self, queries: &[f32]) -> LabResult<Vec<(usize, f32)>> {
        self.run(queries, self.k, None)
    }
    pub fn filtered(&mut self, q: &[f32], k: usize, mask: &[u8]) -> LabResult<Vec<(usize, f32)>> {
        if mask.len() != self.n
            || q.len() != self.d
            || k == 0
            || k > self.k
            || mask.iter().filter(|&&m| m != 0).count() < k
        {
            return Err("invalid mask or k".into());
        }
        self.run(q, k, Some(mask))
    }
    fn run(
        &mut self,
        queries: &[f32],
        k: usize,
        mask: Option<&[u8]>,
    ) -> LabResult<Vec<(usize, f32)>> {
        let (d, n, tiles) = (self.d, self.n, self.tiles);
        if let Some(m) = mask {
            for lane in &self.lanes {
                self.dev.wait_for(&lane.stream)?;
            }
            self.dev.htod_sync_copy_into(m, &mut self.mask)?;
        }
        if queries.len() % d != 0 {
            return Err("incomplete query".into());
        }
        let size = self.batch * d;
        let mut out = Vec::new();
        for wave in queries.chunks(2 * size) {
            let x = pack(wave, d)?;
            // Join any work left in flight by a previously interrupted call.
            for lane in &self.lanes {
                self.dev.wait_for(&lane.stream)?;
            }
            for (lane, q) in self.lanes.iter_mut().zip(x.chunks(size)) {
                self.dev
                    .htod_sync_copy_into(q, &mut lane.q.slice_mut(..q.len()))?;
            }
            for (lane, q) in self.lanes.iter_mut().zip(x.chunks(size)) {
                let b = q.len() / d;
                let (alpha, beta) = (1f32, 0f32);
                let cfg = |cols| LaunchConfig {
                    grid_dim: (cols, b as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let f = self
                    .dev
                    .get_func("rank", "rank_rows")
                    .ok_or("missing kernel")?;
                // SAFETY: column-major base^T [n,d] times queries [d,b] writes n*b
                // scores. Both reductions run after GEMM on the same stream. plan bounds
                // i32 offsets. Lanes share only the read-only database.
                unsafe {
                    use cublasOperation_t::*;
                    use cudaDataType_t::*;
                    cublas::result::gemm_ex(
                        *lane.blas.handle(),
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        n as i32,
                        b as i32,
                        d as i32,
                        &alpha as *const _ as _,
                        *self.base.device_ptr() as _,
                        CUDA_R_16F,
                        d as i32,
                        *lane.q.device_ptr() as _,
                        CUDA_R_16F,
                        d as i32,
                        &beta as *const _ as _,
                        *lane.scores.device_ptr_mut() as _,
                        CUDA_R_32F,
                        n as i32,
                        cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )?;
                    f.clone().launch_on_stream(
                        &lane.stream,
                        cfg(tiles as u32),
                        (
                            &lane.scores,
                            &lane.winners,
                            &mut lane.tmp,
                            &mut lane.ids,
                            n as i32,
                            k as i32,
                            0i32,
                            &self.mask,
                            mask.is_some() as i32,
                        ),
                    )?;
                    f.launch_on_stream(
                        &lane.stream,
                        cfg(1),
                        (
                            &lane.tmp,
                            &lane.ids,
                            &mut lane.values,
                            &mut lane.winners,
                            (tiles * k) as i32,
                            k as i32,
                            1i32,
                            &self.mask,
                            mask.is_some() as i32,
                        ),
                    )?;
                }
            }
            for (lane, q) in self.lanes.iter().zip(x.chunks(size)) {
                self.dev.wait_for(&lane.stream)?;
                let end = q.len() / d * k;
                let ids = self.dev.dtoh_sync_copy(&lane.winners.slice(..end))?;
                let scores = self.dev.dtoh_sync_copy(&lane.values.slice(..end))?;
                out.extend(ids.into_iter().zip(scores).map(|(i, s)| (i as usize, s)));
            }
        }
        Ok(out)
    }
}
#[test]
fn compile_rank() {
    assert!(kernel().unwrap().to_src().contains(".entry rank_rows"))
}
#[test]
fn limits() {
    assert!(plan(100, 7, 1, 1, usize::MAX).is_err());
    assert!(plan(10, 8, 11, 2, usize::MAX).is_err());
    assert_eq!(plan(10, 8, 2, 32, (1 << 30) + 170 + 176).unwrap(), 1);
    assert!(plan(10, 8, 2, 32, 1 << 30).is_err());
}
#[test]
#[ignore = "requires CUDA and cuBLAS"]
fn ties_and_tail() {
    let mut data = vec![0.; 2049 * 8];
    data[2048 * 8] = 1.;
    let mut index = TensorIndex::new(&data, 8, 3, 2, 0).unwrap();
    let mut q = vec![0.; 5 * 8];
    q[0] = 1.;
    q[32] = -1.;
    let r = index.search(&q).unwrap();
    assert_eq!(r.len(), 15);
    assert_eq!(&r[..3], &[(2048, 1.), (0, 0.), (1, 0.)]);
    assert_eq!(&r[12..], &[(0, 0.), (1, 0.), (2, 0.)]);
}
