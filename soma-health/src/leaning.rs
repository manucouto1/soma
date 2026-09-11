//! What a model is **leaning on**: a network can pass every check in
//! [`verdict`](crate::verdict) and be learning the wrong thing. The score with an
//! input **shuffled** minus the score intact — a zero is a value, so not zeroed.

use crate::{Flag, Thresholds};

/// What one input turned out to be worth.
#[derive(Debug, Clone, PartialEq)]
pub struct Contribution {
    /// What it is called — the key of the input, or the node that reads it.
    pub name: String,
    /// Its share of the total drop. **Negative is real** — the model does better
    /// without it — and is left unclamped so somebody sees it.
    pub share: f64,
    /// And the raw difference, in whatever the score was measured in.
    pub drop: f64,
}

/// What is wrong with what a model leans on, the two findings being opposite
/// ends of one worry. Empty is not a clean bill: one input has nothing to compare.
pub fn leaning(shares: &[Contribution], thresholds: &Thresholds) -> Vec<Flag> {
    if shares.len() < 2 {
        return Vec::new();
    }
    let mut flags = Vec::new();
    for one in shares {
        if one.share < thresholds.ignored_input {
            flags.push(Flag::IgnoredInput(one.name.clone()));
        }
    }
    if let Some(most) = shares.iter().max_by(|a, b| {
        a.share
            .partial_cmp(&b.share)
            .unwrap_or(std::cmp::Ordering::Equal)
    }) && most.share > thresholds.sole_reliance
    {
        flags.push(Flag::SoleReliance(most.name.clone()));
    }
    flags
}

/// Raw drops as shares of the **total**, so they add to one. When nothing
/// matters every share is zero, and `IGNORED_INPUT` fires on all of them.
pub fn shares(drops: &[(String, f64)]) -> Vec<Contribution> {
    let total: f64 = drops.iter().map(|(_, drop)| drop.max(0.0)).sum();
    drops
        .iter()
        .map(|(name, drop)| Contribution {
            name: name.clone(),
            share: if total > 0.0 { drop / total } else { 0.0 },
            drop: *drop,
        })
        .collect()
}
