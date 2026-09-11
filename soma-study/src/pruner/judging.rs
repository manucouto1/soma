//! The mechanics every scheme shares: which report is judged, and quantiles.

use super::Reason;

/// The report being judged, or `None`: nothing is pruned before its first.
pub(super) fn latest(mine: &[f64]) -> Option<(usize, f64)> {
    mine.last().map(|&value| (mine.len() - 1, value))
}

/// What a diverged run reports. **Every scheme asks first**: a `NaN` loss does
/// not recover, and those epochs are the cheapest to save.
pub(super) fn not_a_number(at: usize, value: f64) -> Option<Reason> {
    value.is_nan().then_some(Reason::NotANumber { at })
}

/// The `q`-th quantile of sorted values, interpolating, so the median of four
/// is between the middle two and not one of them.
pub(super) fn quantile(sorted: &[f64], q: f64) -> f64 {
    let last = sorted.len() - 1;
    let place = q.clamp(0.0, 1.0) * last as f64;
    let below = place.floor() as usize;
    let above = place.ceil() as usize;
    if below == above {
        sorted[below]
    } else {
        sorted[below] + (sorted[above] - sorted[below]) * (place - below as f64)
    }
}
