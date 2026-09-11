//! Spread on purpose, one prime per knob.

use super::Sampler;
use super::drawing::{draw, splitmix};
use crate::{Point, Space};

/// Cover the space evenly instead of drawing from it evenly: uniform **by
/// construction for every prefix**, where [`Random`](super::Random) is uniform
/// only in expectation — which is what stops two machines proposing neighbours.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Halton {
    /// The seed, which permutes the digits rather than drawing them: without it two
    /// studies of one space search the same order.
    pub seed: u64,
}

impl Halton {
    /// The `trial`-th point. Never runs out, never looks at what finished.
    pub fn ask(
        &self,
        space: &Space,
        trial: usize,
        _seen: &[(Point, Option<f64>)],
    ) -> Option<Point> {
        if space.is_empty() {
            return None;
        }
        Some(Point::of(
            space
                .dimensions()
                .iter()
                .enumerate()
                .map(|(which, (name, dimension))| {
                    let u = radical(prime(which), trial as u64, self.seed, which);
                    (name.clone(), draw(dimension, u))
                })
                .collect(),
        ))
    }
}

/// The index in `base`, read back with its digits reversed and scrambled.
/// Reversing is the trick: consecutive indices differ in their last digit, which
/// becomes the first.
fn radical(base: u64, index: u64, seed: u64, which: usize) -> f64 {
    let mut state = seed ^ (which as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    // **Never zero**, so `digit -> multiplier * digit + offset` permutes the digits
    // rather than mangling them: the cover has to survive the seed.
    let multiplier = 1 + splitmix(&mut state) % (base - 1);
    let (mut left, mut place, mut value) = (index, 1.0 / base as f64, 0.0);
    for _ in 0..places(base) {
        // A fresh offset per place, so it permutes each place and not the whole number.
        let offset = splitmix(&mut state) % base;
        value += ((multiplier * (left % base) + offset) % base) as f64 * place;
        left /= base;
        place /= base as f64;
    }
    value
}

/// How many places are worth scrambling: past the first whose grid is finer than
/// an `f64` tells apart, every digit falls below the rounding.
fn places(base: u64) -> u32 {
    let (mut span, mut count) = (1u64, 0);
    while span < 1 << 53 {
        span *= base;
        count += 1;
    }
    count
}

/// The `which`-th prime, found rather than tabulated: there is no ceiling to write.
fn prime(which: usize) -> u64 {
    let (mut found, mut candidate) = (0, 1u64);
    loop {
        candidate += 1;
        if (2u64..)
            .take_while(|by| by * by <= candidate)
            .all(|by| candidate % by != 0)
        {
            if found == which {
                return candidate;
            }
            found += 1;
        }
    }
}

impl From<Halton> for Sampler {
    fn from(how: Halton) -> Self {
        Self::Halton(how)
    }
}
