//! The mechanics every scheme shares: dealing indices out and reassembling
//! folds. In one place, which is what makes both sides of every fold ascending
//! by construction rather than by each scheme remembering to.

use super::{Fold, PartitionError};
use std::collections::BTreeMap;

/// Fewer than two folds is not a cut, more than samples leaves one empty.
pub(super) fn checked(k: usize, n: usize) -> Result<(), PartitionError> {
    if k < 2 {
        Err(PartitionError::TooFewFolds { k })
    } else if k > n {
        Err(PartitionError::MoreFoldsThanSamples { k, n })
    } else {
        Ok(())
    }
}

/// `0..n`.
pub(super) fn in_order(n: usize) -> Vec<usize> {
    (0..n).collect()
}

/// The order the samples are dealt in: as they came, or shuffled from a seed.
pub(super) fn ordering(n: usize, shuffle: Option<u64>) -> Vec<usize> {
    let mut order = in_order(n);
    if let Some(seed) = shuffle {
        // Fisher-Yates over splitmix64, ours because a seed must mean the same on
        // every machine that reads the same record.
        let mut state = seed;
        for i in (1..order.len()).rev() {
            order.swap(i, (next(&mut state) % (i as u64 + 1)) as usize);
        }
    }
    order
}

/// splitmix64, the reference constants.
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The indices sharing each key, in ascending key order so it is stable.
pub(super) fn grouped_by(keys: &[u32], order: &[usize]) -> BTreeMap<u32, Vec<usize>> {
    let mut out: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for &index in order {
        out.entry(keys[index]).or_default().push(index);
    }
    out
}

/// Groups biggest first, ties by key; fewer groups than folds leaves one empty.
pub(super) fn heaviest_first(
    members: BTreeMap<u32, Vec<usize>>,
    k: usize,
) -> Result<Vec<(u32, Vec<usize>)>, PartitionError> {
    if members.len() < k {
        return Err(PartitionError::TooFewGroups {
            groups: members.len(),
            k,
        });
    }
    let mut ordered: Vec<_> = members.into_iter().collect();
    ordered.sort_by(|(a, one), (b, other)| other.len().cmp(&one.len()).then(a.cmp(b)));
    Ok(ordered)
}

/// `items` into `k` parts, the first `len % k` one longer, so they differ by one.
pub(super) fn deal(items: &[usize], k: usize) -> Vec<Vec<usize>> {
    let (size, extra) = (items.len() / k, items.len() % k);
    let mut out = Vec::with_capacity(k);
    let mut cut = 0;
    for part in 0..k {
        let take = size + usize::from(part < extra);
        out.push(items[cut..cut + take].to_vec());
        cut += take;
    }
    out
}

/// From what is held out to the folds: whoever is not held out, trains.
pub(super) fn assemble(n: usize, tests: Vec<Vec<usize>>) -> Vec<Fold> {
    tests
        .into_iter()
        .map(|test| {
            let mut held = vec![false; n];
            for &index in &test {
                held[index] = true;
            }
            let mut test = test;
            test.sort_unstable();
            Fold {
                train: (0..n).filter(|index| !held[*index]).collect(),
                test,
            }
        })
        .collect()
}
