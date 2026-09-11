//! `k` folds over the samples, each held out in turn.

use super::dealing::{assemble, checked, deal, ordering};
use super::{Fold, Partition, PartitionError};
use crate::Samples;
use std::fmt;

/// The plain cut: `k` parts, each held out while the rest train. `LeaveOneOut`
/// is `k = n` and a holdout is fold 0 — a scheme that is a parameter is
/// a name you have to remember for nothing.
///
/// ```
/// use somatize_study::{KFold, Samples};
///
/// let folds = KFold { k: 5, shuffle: Some(0) }.folds(&Samples::of(100))?;
/// assert_eq!(folds.len(), 5);
/// # Ok::<(), somatize_study::PartitionError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KFold {
    /// How many folds.
    pub k: usize,
    /// The seed, or `None` for the order they came in. One field for both, so
    /// "shuffled but not reproducible" cannot be written down.
    pub shuffle: Option<u64>,
}

impl KFold {
    /// The folds, in order. It uses neither the classes nor the groups.
    pub fn folds(&self, samples: &Samples) -> Result<Vec<Fold>, PartitionError> {
        let n = samples.n();
        checked(self.k, n)?;
        Ok(assemble(n, deal(&ordering(n, self.shuffle), self.k)))
    }
}

impl fmt::Display for KFold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        super::scheme(f, "kfold", self.k, self.shuffle)
    }
}

impl From<KFold> for Partition {
    fn from(cut: KFold) -> Self {
        Self::KFold(cut)
    }
}
