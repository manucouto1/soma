//! The mechanics every scheme shares: a stream of numbers that is the same on
//! every machine, and moving between a knob and the line its values live on.

use crate::{Dimension, Setting};

/// splitmix64, the reference constants. Ours and not a crate's because a seed has
/// to mean the same thing on every machine that reads the same record.
pub(super) fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A number in `0.0..1.0`, from the top 53 bits — every one an `f64` tells apart.
pub(super) fn unit(state: &mut u64) -> f64 {
    (splitmix(state) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// The stream this trial draws from: a function of the seed and the **index**,
/// never of what came before, so trial 7 is the same whoever asks.
pub(super) fn stream(seed: u64, trial: usize) -> u64 {
    seed ^ (trial as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// A number in `0.0..1.0` placed into the knob.
pub(super) fn draw(dimension: &Dimension, u: f64) -> Setting {
    match dimension {
        Dimension::Real { low, high, log } => {
            let (from, to) = span(dimension);
            let value = from + u * (to - from);
            Setting::Real(if *log {
                value.exp().clamp(*low, *high)
            } else {
                value.clamp(*low, *high)
            })
        }
        Dimension::Int { low, high } => {
            let many = (high - low + 1) as f64;
            Setting::Int((low + (u * many) as i64).min(*high))
        }
        Dimension::Choice(options) => {
            let which = ((u * options.len() as f64) as usize).min(options.len() - 1);
            Setting::Choice(options[which].clone())
        }
    }
}

/// The two ends of a knob's line: logarithms when it is logarithmic, indices when
/// it is a choice.
pub(super) fn span(dimension: &Dimension) -> (f64, f64) {
    match dimension {
        Dimension::Real {
            low,
            high,
            log: true,
        } => (low.ln(), high.ln()),
        Dimension::Real {
            low,
            high,
            log: false,
        } => (*low, *high),
        Dimension::Int { low, high } => (*low as f64, *high as f64),
        Dimension::Choice(options) => (0.0, (options.len() - 1) as f64),
    }
}

/// Where on that line a setting sits, or `None` if it is not this knob's kind —
/// what a point recorded against a space that has since changed looks like.
pub(super) fn coordinate(dimension: &Dimension, setting: &Setting) -> Option<f64> {
    match (dimension, setting) {
        (Dimension::Real { log: true, .. }, Setting::Real(value)) if *value > 0.0 => {
            Some(value.ln())
        }
        (Dimension::Real { log: false, .. }, Setting::Real(value)) => Some(*value),
        (Dimension::Int { .. }, Setting::Int(value)) => Some(*value as f64),
        (Dimension::Choice(options), Setting::Choice(option)) => options
            .iter()
            .position(|taken| taken == option)
            .map(|which| which as f64),
        _ => None,
    }
}

/// Back from that line to a value, with whatever fell off the ends pulled back on.
pub(super) fn settle(dimension: &Dimension, place: f64) -> Setting {
    match dimension {
        Dimension::Real { low, high, log } => Setting::Real(if *log {
            place.exp().clamp(*low, *high)
        } else {
            place.clamp(*low, *high)
        }),
        Dimension::Int { low, high } => Setting::Int((place.round() as i64).clamp(*low, *high)),
        Dimension::Choice(options) => {
            let which = (place.round().max(0.0) as usize).min(options.len() - 1);
            Setting::Choice(options[which].clone())
        }
    }
}

/// One draw from a bell around `centre`, by Box-Muller; the pair's second is
/// thrown away, which saves carrying a half-used draw around.
pub(super) fn bell(state: &mut u64, centre: f64, width: f64) -> f64 {
    let (one, other) = (unit(state).max(f64::MIN_POSITIVE), unit(state));
    centre + width * (-2.0 * one.ln()).sqrt() * (std::f64::consts::TAU * other).cos()
}
