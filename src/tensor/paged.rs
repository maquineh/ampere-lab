//! One FP16 page and one lane for the serialized database worker.
use super::{Selection, TensorIndex};
use crate::{pack, LabResult};
use cudarc::driver::*;

const MAX_ROWS: usize = 2_000_000;
const MAX_K: usize = 32;

// Match VRAM classes, including cards reporting slightly less than nominal size.
fn profile_budget(total: usize, neural: bool) -> usize {
    let (cap, reserve) = if total >= 23 << 30 { (18, 2) } else { (8, 1) };
    ((cap - if neural { 2 } else { 0 }) << 30).min(total.saturating_sub(reserve << 30))
}

// Includes the FP16 base and query, FP32 scores, candidate IDs, and both
// stages of ranking scratch. All operands are bounded before multiplication.
fn page_capacity(rows: usize, d: usize, free: usize, total: usize) -> LabResult<usize> {
    if rows == 0 || !(8..=8192).contains(&d) || d % 8 != 0 {
        return Err("GPU requires nonempty rows of dimension 8..8192 divisible by 8".into());
    }
    let neural = std::env::var("AMPERE_ONNX_DEVICE").as_deref() == Ok("cuda");
    let reserve = if total >= 23 << 30 { 2 } else { 1 };
    let budget = free
        .saturating_sub(reserve << 30)
        .min(profile_budget(total, neural));
    let bytes = |n: usize| 2 * n * d + 2 * d + 8 * n + 8 * MAX_K.min(n) * (1 + n.div_ceil(2048));
    let (mut lo, mut hi) = (0, rows.min(MAX_ROWS));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if bytes(mid) <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        return Err("insufficient VRAM including 1 GiB margin".into());
    }
    Ok(lo)
}

/// Binds one immutable database snapshot to a reusable device allocation.
/// Row numbers must keep their meaning for the lifetime of this object.
pub struct PagedTensorIndex {
    index: TensorIndex,
    selection: CudaSlice<i32>,
    rows: usize,
    loaded: Option<usize>,
}

impl PagedTensorIndex {
    pub fn new(rows: usize, d: usize, device: usize) -> LabResult<Self> {
        page_capacity(rows, d, usize::MAX, 10 << 30)?;
        let (dev, handles) = TensorIndex::device(device, 1)?;
        let (free, total) = cudarc::driver::result::mem_get_info()?;
        let n = page_capacity(rows, d, free, total)?;
        let selection = dev.alloc_zeros(n)?;
        let base = dev.alloc_zeros(n * d)?;
        let index = TensorIndex::with_base(dev, handles, base, n, d, MAX_K.min(n), 1)?;
        Ok(Self {
            index,
            selection,
            rows,
            loaded: None,
        })
    }

    fn load_page<'a>(
        &mut self,
        start: usize,
        len: usize,
        row: &impl Fn(usize) -> &'a [f32],
    ) -> LabResult<()> {
        if self.loaded == Some(start) {
            return Ok(());
        }
        self.loaded = None; // A failed partial upload must never become a cache hit.
        let d = self.index.d;
        let chunk = (1 << 18) / d;
        let mut staging = Vec::with_capacity(chunk.min(len) * d);
        for offset in (0..len).step_by(chunk) {
            let end = len.min(offset + chunk);
            staging.clear();
            for i in offset..end {
                let x = row(start + i);
                if x.len() != d {
                    return Err("GPU snapshot dimension mismatch".into());
                }
                staging.extend_from_slice(x);
            }
            self.index.dev.htod_sync_copy_into(
                &pack(&staging, d)?,
                &mut self.index.base.slice_mut(offset * d..end * d),
            )?;
        }
        self.loaded = Some(start);
        Ok(())
    }

    pub fn search<'a>(
        &mut self,
        query: &[f32],
        mut candidates: Vec<usize>,
        k: usize,
        row: impl Fn(usize) -> &'a [f32],
    ) -> LabResult<Vec<(usize, f32)>> {
        if query.len() != self.index.d
            || candidates.len() > MAX_ROWS
            || k == 0
            || k.min(candidates.len()) > MAX_K
        {
            return Err("invalid GPU query dimension, candidate count or K".into());
        }
        candidates.sort_unstable();
        candidates.dedup();
        if candidates.last().is_some_and(|&i| i >= self.rows) {
            return Err("GPU candidate outside snapshot".into());
        }
        let q = pack(query, self.index.d)?;
        let page = self.index.n;
        let mut best = Vec::new();
        // Respect dependencies even after an earlier launch or readback failed.
        self.index.dev.wait_for(&self.index.lanes[0].stream)?;
        self.index
            .dev
            .htod_sync_copy_into(&q, &mut self.index.lanes[0].q)?;
        for ids in candidates.chunk_by(|a, b| a / page == b / page) {
            let start = ids[0] / page * page;
            let len = page.min(self.rows - start);
            self.load_page(start, len, &row)?;
            // Score the contiguous span between the first and last eligible row.
            // Gaps are excluded by the indexed first reduction, before taking top K.
            let first = ids[0];
            let span = ids[ids.len() - 1] - first + 1;
            let count = ids.len().min(k);
            let dev = &self.index.dev;
            let selection = if ids.len() == span {
                Selection::All
            } else {
                let offsets: Vec<_> = ids.iter().map(|i| (i - first) as i32).collect();
                dev.htod_sync_copy_into(&offsets, &mut self.selection.slice_mut(..offsets.len()))?;
                Selection::Ids(self.selection.slice(..offsets.len()))
            };
            let d = self.index.d;
            let offset = (first - start) * d;
            let base = self.index.base.slice(offset..offset + span * d);
            let lane = &mut self.index.lanes[0];
            lane.rank(dev, &base, d, 1, count, selection)?;
            dev.wait_for(&lane.stream)?;
            let winners = dev.dtoh_sync_copy(&lane.winners.slice(..count))?;
            let scores = dev.dtoh_sync_copy(&lane.values.slice(..count))?;
            for (id, score) in winners.into_iter().zip(scores) {
                let i = usize::try_from(id)?;
                if i >= span || ids.binary_search(&(first + i)).is_err() {
                    return Err("invalid GPU result".into());
                }
                best.push((first + i, score));
            }
            best.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            best.truncate(k);
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_profiles() {
        assert_eq!(profile_budget(10 << 30, true), 6 << 30);
        assert_eq!(profile_budget(24 << 30, true), 16 << 30);
        assert_eq!(profile_budget(24 << 30, false), 18 << 30);
        assert!(page_capacity(100, 8, 2 << 30, 24 << 30).is_err());
    }
    #[test]
    fn page_budget() {
        let small = |r, d, f| page_capacity(r, d, f, 10 << 30);
        let reserve = 1usize << 30;
        assert!(small(1, 8, reserve + 55).is_err());
        assert_eq!(small(100, 8, reserve + 56).unwrap(), 1);
        assert_eq!(small(100, 8, reserve + 4016).unwrap(), 100);
        assert_eq!(small(usize::MAX, 8, usize::MAX).unwrap(), MAX_ROWS);
        assert!(small(usize::MAX, 8192, usize::MAX).unwrap() < 524288);
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    #[ignore = "requires CUDA and cuBLAS"]
    fn filtered_pages_and_reuse() {
        let mut gpu = PagedTensorIndex::new(2050, 8, 0).unwrap();
        // Force a second, short page without needing a large device or corpus.
        gpu.rows = 2053;
        let q = [1., 0., 0., 0., 0., 0., 0., 0.];
        let negative = [-1., 0., 0., 0., 0., 0., 0., 0.];
        let reads = Cell::new(0);
        let row = |i| {
            reads.set(reads.get() + 1);
            if i == 1 || i >= 2048 {
                &q[..]
            } else {
                &negative[..]
            }
        };
        let hits = gpu.search(&q, (0..2050).collect(), 3, row).unwrap();
        assert_eq!(hits, [(1, 1.), (2048, 1.), (2049, 1.)]);
        let hits = gpu.search(&q, vec![2049, 4, 2], 2, row).unwrap();
        assert_eq!(hits, [(2049, 1.), (2, -1.)]);
        assert_eq!(reads.get(), 2050);
        let hits = gpu.search(&q, vec![2052, 2048, 4, 2050], 3, row).unwrap();
        assert_eq!(hits, [(2048, 1.), (2050, 1.), (2052, 1.)]);
        assert_eq!(reads.get(), 2053);
        assert!(gpu.search(&q, vec![2053], 1, row).is_err());
    }
}
