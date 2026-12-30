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
    mask: Option<CudaSlice<u8>>,
    n: usize,
    d: usize,
    k: usize,
    batch: usize,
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
        let (dev, handles) = Self::device(id, 2)?;
        let batch = plan(n, d, k, batch, cudarc::driver::result::mem_get_info()?.0)?;
        let base = dev.htod_sync_copy(&pack(data, d)?)?;
        let mask = dev.alloc_zeros(n)?;
        let mut index = Self::with_base(dev, handles, base, n, d, k, batch)?;
        index.mask = Some(mask);
        Ok(index)
    }
    fn device(id: usize, lanes: usize) -> LabResult<(Arc<CudaDevice>, Vec<CudaBlas>)> {
        let dev = CudaDevice::new_with_stream(id)?;
        dev.load_ptx(kernel()?, "rank", &["rank_rows"])?;
        let handles = (0..lanes)
            .map(|_| CudaBlas::new(dev.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((dev, handles))
    }
    fn with_base(
        dev: Arc<CudaDevice>,
        handles: Vec<CudaBlas>,
        base: CudaSlice<u16>,
        n: usize,
        d: usize,
        k: usize,
        batch: usize,
    ) -> LabResult<Self> {
        let tiles = n.div_ceil(2048);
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
            "{} | FP16 base {:.2} MiB | batch {batch} | {} streams",
            dev.name()?,
            n as f64 * d as f64 / 524288.,
            lanes.len()
        );
        Ok(Self {
            mask: None,
            lanes,
            dev,
            base,
            n,
            d,
            k,
            batch,
        })
    }
    /// Flat query-major (row id, approximate cosine) results, k entries per query.
    pub fn search(&mut self, queries: &[f32]) -> LabResult<Vec<(usize, f32)>> {
        self.run(queries, self.k, false)
    }
    /// Rank a single query over the rows marked by nonzero mask bytes.
    pub fn filtered(&mut self, q: &[f32], k: usize, mask: &[u8]) -> LabResult<Vec<(usize, f32)>> {
        if mask.len() != self.n
            || q.len() != self.d
            || k == 0
            || k > self.k
            || mask.iter().filter(|&&m| m != 0).take(k).count() < k
        {
            return Err("invalid mask or k".into());
        }
        for lane in &self.lanes {
            self.dev.wait_for(&lane.stream)?;
        }
        self.dev
            .htod_sync_copy_into(mask, self.mask.as_mut().ok_or("missing mask buffer")?)?;
        self.run(q, k, true)
    }
    fn run(&mut self, queries: &[f32], k: usize, masked: bool) -> LabResult<Vec<(usize, f32)>> {
        let d = self.d;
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
                let selection = if masked {
                    Selection::Mask(self.mask.as_ref().ok_or("missing mask buffer")?)
                } else {
                    Selection::All
                };
                lane.rank(&self.dev, &self.base, d, b, k, selection)?;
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
enum Selection<'a> {
    All,
    Ids(CudaView<'a, i32>),
    Mask(&'a CudaSlice<u8>),
}
impl Lane {
    fn rank(
        &mut self,
        dev: &Arc<CudaDevice>,
        base: &impl DevicePtr<u16>,
        d: usize,
        b: usize,
        k: usize,
        selection: Selection<'_>,
    ) -> LabResult<()> {
        let n = base.len() / d;
        // The first reduction interprets the device pointer according to its mode.
        let (eligible, mode, source) = match selection {
            Selection::All => (n, 0i32, 0u64),
            Selection::Ids(ids) => (ids.len(), 2, *ids.device_ptr()),
            Selection::Mask(mask) => (n, 3, *mask.device_ptr()),
        };
        let tiles = eligible.div_ceil(2048);
        let (alpha, beta) = (1f32, 0f32);
        let cfg = |cols| LaunchConfig {
            grid_dim: (cols, b as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let f = dev.get_func("rank", "rank_rows").ok_or("missing kernel")?;
        // SAFETY: column-major base^T [n,d] times queries [d,b] writes n*b
        // scores. Both reductions run after GEMM on the same stream. The caller
        // bounds the row IDs, reduction scratch and i32 score offsets.
        unsafe {
            use cublasOperation_t::*;
            use cudaDataType_t::*;
            cublas::result::gemm_ex(
                *self.blas.handle(),
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n as i32,
                b as i32,
                d as i32,
                &alpha as *const _ as _,
                *base.device_ptr() as _,
                CUDA_R_16F,
                d as i32,
                *self.q.device_ptr() as _,
                CUDA_R_16F,
                d as i32,
                &beta as *const _ as _,
                *self.scores.device_ptr_mut() as _,
                CUDA_R_32F,
                n as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )?;
            f.clone().launch_on_stream(
                &self.stream,
                cfg(tiles as u32),
                (
                    &self.scores,
                    source,
                    &mut self.tmp,
                    &mut self.ids,
                    eligible as i32,
                    k as i32,
                    mode,
                    n as i32,
                ),
            )?;
            f.launch_on_stream(
                &self.stream,
                cfg(1),
                (
                    &self.tmp,
                    &self.ids,
                    &mut self.values,
                    &mut self.winners,
                    (tiles * k) as i32,
                    k as i32,
                    1i32,
                    (tiles * k) as i32,
                ),
            )?;
        }
        Ok(())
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
    let mut mask = vec![0; 2049];
    mask[42] = 1;
    mask[2048] = 2;
    assert_eq!(
        index.filtered(&q[..8], 2, &mask).unwrap(),
        [(2048, 1.), (42, 0.)]
    );
    assert!(index.filtered(&q[..8], 3, &mask).is_err());
    assert_eq!(index.search(&q).unwrap(), r);
}

mod paged;
pub use paged::PagedTensorIndex;
