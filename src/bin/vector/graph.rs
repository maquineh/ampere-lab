use super::*;
use std::collections::{hash_map::DefaultHasher, HashSet};
use std::hash::{Hash, Hasher};
const M: usize = 12;
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct Graph {
    edges: Vec<Vec<Vec<usize>>>,
    entry: Option<usize>,
}
impl Graph {
    fn layer(&self, rows: &[Row], q: &[f32], start: usize, l: usize, ef: usize) -> Vec<usize> {
        let mut seen = HashSet::from([start]);
        let mut beam = vec![(dist(q, &rows[start].x), start, false)];
        while let Some(pos) = beam.iter().position(|a| !a.2) {
            beam[pos].2 = true;
            for &j in &self.edges[beam[pos].1][l] {
                if !seen.insert(j) {
                    continue;
                }
                let d = dist(q, &rows[j].x);
                let at = beam.partition_point(|a| a.0 <= d);
                if at < ef {
                    beam.insert(at, (d, j, false));
                    beam.truncate(ef);
                }
            }
        }
        beam.into_iter().map(|a| a.1).collect()
    }
    pub(super) fn search(&self, rows: &[Row], q: &[f32], ef: usize) -> Vec<usize> {
        let Some(mut e) = self.entry else {
            return vec![];
        };
        for l in (1..self.edges[e].len()).rev() {
            e = self.layer(rows, q, e, l, 1)[0]
        }
        self.layer(rows, q, e, 0, ef)
    }
    pub(super) fn insert(&mut self, rows: &[Row], i: usize) {
        let mut h = DefaultHasher::new();
        rows[i].id.hash(&mut h);
        let level = (h.finish().trailing_zeros() as usize / 3).min(8);
        self.edges.push(vec![vec![]; level + 1]);
        let Some(mut e) = self.entry else {
            self.entry = Some(i);
            return;
        };
        let height = self.edges[e].len();
        let q = &rows[i].x;
        for l in (0..height).rev() {
            if l > level {
                e = self.layer(rows, q, e, l, 1)[0];
                continue;
            }
            let mut nearest = self.layer(rows, q, e, l, 64);
            nearest.truncate(M);
            e = nearest[0];
            for &j in &nearest {
                let links = &mut self.edges[j][l];
                links.push(i);
                if links.len() > M * 2 {
                    links.sort_by_cached_key(|&a| dist(&rows[j].x, &rows[a].x).to_bits());
                    links.truncate(M * 2);
                }
            }
            self.edges[i][l] = nearest;
        }
        if level >= height {
            self.entry = Some(i)
        }
    }
    pub(super) fn remove(&mut self, i: usize, rows: &[Row]) {
        // Compact row IDs and bridge the removed node's neighbors.
        let old = self.edges.remove(i);
        for (j, node) in self.edges.iter_mut().enumerate() {
            for (l, links) in node.iter_mut().enumerate() {
                if links.contains(&i) {
                    links.extend_from_slice(&old[l]);
                    links.sort_unstable();
                    links.dedup();
                }
                links.retain(|&v| v != i);
                for v in links.iter_mut() {
                    if *v > i {
                        *v -= 1
                    }
                }
                links.retain(|&v| v != j);
                if links.len() > 2 * M {
                    links.sort_by_cached_key(|&v| dist(&rows[j].x, &rows[v].x).to_bits());
                    links.truncate(2 * M);
                }
            }
        }
        self.entry = (0..self.edges.len()).max_by_key(|&j| self.edges[j].len());
    }
}
