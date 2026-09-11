//! Spread on purpose, and without a seam.

use super::Sampler;
use super::drawing::{draw, splitmix};
use crate::{Point, Space};

/// Cover the space evenly, one binary bisection per knob: uniform for every
/// prefix, like [`Halton`](super::Halton), but base two for every knob. **Built on
/// wrong direction numbers it does not fail, it covers worse and nobody finds
/// out** — these are Joe and Kuo's (2008), checked against published values.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Sobol {
    /// The seed, which shifts the digits rather than drawing them: without it
    /// two studies of one space walk the same order.
    pub seed: u64,
}

/// How many knobs the table reaches, and so how many this can search.
pub const KNOBS: usize = 32;

/// Bits per direction number: the width of the arithmetic, so the period.
const BITS: usize = 32;

impl Sobol {
    /// The `trial`-th point, or `None` past [`KNOBS`]. Never runs out, never
    /// looks at what finished.
    pub fn ask(
        &self,
        space: &Space,
        trial: usize,
        _seen: &[(Point, Option<f64>)],
    ) -> Option<Point> {
        if space.is_empty() || space.len() > KNOBS {
            return None;
        }
        // Gray code: consecutive trials differ in one bit, so each point is the one
        // before with a single direction number flipped in — which balances every prefix.
        let step = trial as u64 ^ (trial as u64 >> 1);
        Some(Point::of(
            space
                .dimensions()
                .iter()
                .enumerate()
                .map(|(which, (name, dimension))| {
                    let numbers = directions(which);
                    let mut place = shift(self.seed, which);
                    for (bit, number) in numbers.iter().enumerate() {
                        if (step >> bit) & 1 == 1 {
                            place ^= number;
                        }
                    }
                    let u = place as f64 / (1u64 << BITS) as f64;
                    (name.clone(), draw(dimension, u))
                })
                .collect(),
        ))
    }
}

/// This knob's direction numbers: the `i`-th folds in when bit `i` is set. The
/// first `s` come from the table, the rest from the polynomial's recurrence.
fn directions(which: usize) -> [u32; BITS] {
    let (a, m) = DIRECTIONS[which];
    let mut numbers = [0u32; BITS];
    // The first knob has no polynomial: its numbers are a single one walking right.
    if m.is_empty() {
        for (i, number) in numbers.iter_mut().enumerate() {
            *number = 1 << (BITS - 1 - i);
        }
        return numbers;
    }
    let s = m.len();
    for i in 0..s {
        numbers[i] = m[i] << (BITS - 1 - i);
    }
    for i in s..BITS {
        numbers[i] = numbers[i - s] ^ (numbers[i - s] >> s);
        for k in 1..s {
            numbers[i] ^= ((a >> (s - 1 - k)) & 1) * numbers[i - k];
        }
    }
    numbers
}

/// A **digital shift** and not a rearrangement: xoring a constant moves the whole
/// set without changing which cell each point is in, so the cover survives.
fn shift(seed: u64, which: usize) -> u32 {
    let mut state = seed ^ (which as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    splitmix(&mut state) as u32
}

/// Joe and Kuo's direction numbers, `(middle coefficients, starting numbers)` per
/// knob. *Constructing Sobol sequences with better two-dimensional projections*,
/// SIAM J. Sci. Comput. 30, 2635-2654 (2008).
const DIRECTIONS: [(u32, &[u32]); KNOBS] = [
    (0, &[]),
    (0, &[1]),
    (1, &[1, 3]),
    (1, &[1, 3, 1]),
    (2, &[1, 1, 1]),
    (1, &[1, 1, 3, 3]),
    (4, &[1, 3, 5, 13]),
    (2, &[1, 1, 5, 5, 17]),
    (4, &[1, 1, 5, 5, 5]),
    (7, &[1, 1, 7, 11, 19]),
    (11, &[1, 1, 5, 1, 1]),
    (13, &[1, 1, 1, 3, 11]),
    (14, &[1, 3, 5, 5, 31]),
    (1, &[1, 3, 3, 9, 7, 49]),
    (13, &[1, 1, 1, 15, 21, 21]),
    (16, &[1, 3, 1, 13, 27, 49]),
    (19, &[1, 1, 1, 15, 7, 5]),
    (22, &[1, 3, 1, 15, 13, 25]),
    (25, &[1, 1, 5, 5, 19, 61]),
    (1, &[1, 3, 7, 11, 23, 15, 103]),
    (4, &[1, 3, 7, 13, 13, 15, 69]),
    (7, &[1, 1, 3, 13, 7, 35, 63]),
    (8, &[1, 3, 5, 9, 1, 25, 53]),
    (14, &[1, 3, 1, 13, 9, 35, 107]),
    (19, &[1, 3, 1, 5, 27, 61, 31]),
    (21, &[1, 1, 5, 11, 19, 41, 61]),
    (28, &[1, 3, 5, 3, 3, 13, 69]),
    (31, &[1, 1, 7, 13, 1, 19, 1]),
    (32, &[1, 3, 7, 5, 13, 19, 59]),
    (37, &[1, 1, 3, 9, 25, 29, 41]),
    (41, &[1, 3, 5, 13, 23, 1, 55]),
    (42, &[1, 3, 7, 3, 13, 59, 17]),
];

impl From<Sobol> for Sampler {
    fn from(how: Sobol) -> Self {
        Self::Sobol(how)
    }
}
