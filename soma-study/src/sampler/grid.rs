//! Every combination, in order, until there are none left.

use super::Sampler;
use super::drawing::span;
use crate::{Dimension, Point, Setting, Space};

/// Walk the whole space and stop: the only scheme that **runs out**, so `ask`
/// answers `None` and a study written as a `for` ends without being told a number.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Grid {
    /// How many values to take from each continuous knob.
    pub steps: usize,
}

impl Grid {
    /// The `trial`-th combination, or `None` when there are no more. A function of the
    /// space and the index alone: no seed, and no look at what finished.
    pub fn ask(
        &self,
        space: &Space,
        trial: usize,
        _seen: &[(Point, Option<f64>)],
    ) -> Option<Point> {
        if space.is_empty() || trial >= self.total(space) {
            return None;
        }
        let mut left = trial;
        let mut settings = Vec::with_capacity(space.len());
        for (name, dimension) in space.dimensions() {
            let many = dimension.grid_of(self.steps);
            settings.push((name.clone(), nth(dimension, left % many, many)));
            left /= many;
        }
        Some(Point::of(settings))
    }

    /// How many combinations there are, which is how many trials a grid search **is**.
    pub fn total(&self, space: &Space) -> usize {
        if space.is_empty() {
            return 0;
        }
        space
            .dimensions()
            .iter()
            .map(|(_, dimension)| dimension.grid_of(self.steps))
            .product()
    }
}

/// The `which`-th of `many` values of this knob, ends included.
fn nth(dimension: &Dimension, which: usize, many: usize) -> Setting {
    if let Dimension::Choice(options) = dimension {
        return Setting::Choice(options[which.min(options.len() - 1)].clone());
    }
    let (from, to) = span(dimension);
    // With one value there is no interval to divide, and the bottom surprises less.
    let place = if many <= 1 {
        from
    } else {
        from + (to - from) * which as f64 / (many - 1) as f64
    };
    super::drawing::settle(dimension, place)
}

impl From<Grid> for Sampler {
    fn from(how: Grid) -> Self {
        Self::Grid(how)
    }
}
