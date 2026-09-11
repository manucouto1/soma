//! Judged against the trials that already finished.

use super::judging::{latest, not_a_number, quantile};
use super::{Pruner, Reason, Verdict};
use crate::Goal;
use std::fmt;

/// Prune what is doing worse at this step than `p` percent of the others, so
/// **the median pruner is `p = 50`** and needs no scheme of its own. Compares
/// each trial's **best so far**, never its latest: one bad epoch is noise.
#[derive(Debug, Clone, PartialEq)]
pub struct Percentile {
    /// `0`..`100`, and **the share kept** — smaller prunes more, as optuna reads it.
    pub p: f64,
    /// Which way is better.
    pub goal: Goal,
    /// No verdict before this many reports, which buys a slow starter its epochs.
    pub warmup: usize,
    /// No verdict until this many others reached this step, or the first to finish
    /// becomes the bar.
    pub startup: usize,
}

impl Percentile {
    /// The median: `p = 50`.
    pub fn median(goal: Goal, warmup: usize, startup: usize) -> Self {
        Self {
            p: 50.0,
            goal,
            warmup,
            startup,
        }
    }

    /// Continue, or the reason not to.
    pub fn verdict(&self, mine: &[f64], others: &[Vec<f64>]) -> Verdict {
        let Some((at, value)) = latest(mine) else {
            return Verdict::Continue;
        };
        if let Some(why) = not_a_number(at, value) {
            return Verdict::Prune(why);
        }
        if mine.len() <= self.warmup {
            return Verdict::Continue;
        }

        // Only the ones that got this far: step 2 says nothing about step 7.
        let mut bar: Vec<f64> = others
            .iter()
            .filter(|curve| curve.len() > at)
            .filter_map(|curve| self.goal.best_of(&curve[..=at]))
            .collect();
        if bar.len() < self.startup.max(1) {
            return Verdict::Continue;
        }
        bar.sort_by(|one, other| one.total_cmp(other));

        // From the good end, whichever it is, so the two directions stay symmetric.
        let bar = quantile(
            &bar,
            match self.goal {
                Goal::Minimize => self.p / 100.0,
                Goal::Maximize => 1.0 - self.p / 100.0,
            },
        );

        match self.goal.best_of(mine) {
            Some(best) if self.goal.better(bar, best) => {
                Verdict::Prune(Reason::Worse { than: bar, at })
            }
            _ => Verdict::Continue,
        }
    }
}

impl fmt::Display for Percentile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "percentile:{}:{}:warmup:{}:startup:{}",
            self.p, self.goal, self.warmup, self.startup
        )
    }
}

impl From<Percentile> for Pruner {
    fn from(rule: Percentile) -> Self {
        Self::Percentile(rule)
    }
}
