//! Whether what happened is healthy. **An opinion, and it says so.**
//!
//! Numbers in, [`Flag`]s out, nothing measured here — so a diagnosis is
//! reproducible from a stored record and changing a threshold costs a scan.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod flag;
mod leaning;
mod seen;
mod thresholds;

pub use flag::Flag;
pub use leaning::{Contribution, leaning, shares};
pub use seen::Seen;
pub use thresholds::Thresholds;

/// Everything wrong with what was seen, worst first. Empty is not healthy: a
/// metric nobody measured cannot flag, and [`Seen`] says which those were.
pub fn verdict(seen: &Seen, thresholds: &Thresholds) -> Vec<Flag> {
    let mut flags = Vec::new();
    if seen.nan {
        flags.push(Flag::Nan);
    }
    if seen.inf {
        flags.push(Flag::Inf);
    }
    if let Some(norm) = seen.grad_norm {
        if norm < thresholds.grad_low {
            flags.push(Flag::Vanishing);
        } else if norm > thresholds.grad_high {
            flags.push(Flag::Exploding);
        }
    }
    // One-sided: growing is the half measured to separate. See `gain_drift`.
    if seen
        .signal_gain
        .is_some_and(|gain| gain > thresholds.gain_drift)
    {
        flags.push(Flag::MissingNormalisation);
    }
    // The maximum over the window, never the mean.
    if seen.zero_frac_max.is_some_and(|f| f > thresholds.dead_frac) {
        flags.push(Flag::Dead);
    }
    if seen
        .sat_frac_max
        .is_some_and(|f| f > thresholds.saturated_frac)
    {
        flags.push(Flag::Saturated);
    }
    if let Some(ratio) = seen.update_ratio {
        if ratio < thresholds.update_low {
            flags.push(Flag::Stalled);
        } else if ratio > thresholds.update_high {
            flags.push(Flag::Overstepping);
        }
    }
    if seen.dead_channels > 0 {
        flags.push(Flag::DeadChannels(seen.dead_channels));
    }
    if seen.ignored_channels > 0 {
        flags.push(Flag::IgnoredChannels(seen.ignored_channels));
    }
    if seen
        .group_cka
        .is_some_and(|cka| cka > thresholds.leakage_cka)
    {
        flags.push(Flag::Leakage);
    }
    if narrowing(seen, thresholds) {
        flags.push(Flag::Narrowing);
    }
    if losing_plasticity(seen, thresholds) {
        flags.push(Flag::LosingPlasticity);
    }
    flags
}

/// Whether the update collapsed into a few directions, against this run's own
/// median — a substitute for Huang et al. (2026)'s baseline that **was measured
/// and does not hold**, so the bound is `0.0` and this never fires.
fn narrowing(seen: &Seen, thresholds: &Thresholds) -> bool {
    if thresholds.narrowing_of_usual <= 0.0 {
        return false;
    }
    let (Some(rank), Some(usual)) = (seen.update_rank, seen.update_rank_usual) else {
        return false;
    };
    usual > 0.0 && rank / usual < thresholds.narrowing_of_usual
}

/// Whether the network can still learn anything new. A conjunction on purpose
/// (Dohare et al., 2024): any one of the three alone is a network that trains.
fn losing_plasticity(seen: &Seen, thresholds: &Thresholds) -> bool {
    let (Some(weights), Some(rank), Some(dormant)) = (
        seen.param_norm_slope,
        seen.eff_rank_slope,
        seen.dormancy_frac,
    ) else {
        return false;
    };
    weights > thresholds.plasticity_growth
        && rank < -thresholds.plasticity_growth
        && dormant > thresholds.dormant_frac
}
