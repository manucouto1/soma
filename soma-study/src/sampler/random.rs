//! Drawn from the space, looking at nothing else.

use super::Sampler;
use super::drawing::{draw, stream, unit};
use crate::{Point, Space};

/// Uniform in every knob, independently. The baseline and not a straw man: over a
/// space where few knobs matter it beats a grid (Bergstra and Bengio, 2012).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Random {
    /// The seed. There is no "unseeded": a search you cannot re-run you cannot check.
    pub seed: u64,
}

impl Random {
    /// The `trial`-th point. Never runs out and never looks at what finished.
    pub fn ask(
        &self,
        space: &Space,
        trial: usize,
        _seen: &[(Point, Option<f64>)],
    ) -> Option<Point> {
        if space.is_empty() {
            return None;
        }
        let mut state = stream(self.seed, trial);
        Some(Point::of(
            space
                .dimensions()
                .iter()
                .map(|(name, dimension)| (name.clone(), draw(dimension, unit(&mut state))))
                .collect(),
        ))
    }
}

impl From<Random> for Sampler {
    fn from(how: Random) -> Self {
        Self::Random(how)
    }
}
