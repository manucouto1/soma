//! Where to look next. Each scheme is its own type with its own `ask`, and
//! [`Sampler`] is the family for when the scheme arrives as data.

mod drawing;
mod grid;
mod halton;
mod random;
mod sobol;
mod tpe;

pub use grid::Grid;
pub use halton::Halton;
pub use random::Random;
pub use sobol::{KNOBS, Sobol};
pub use tpe::Tpe;

use crate::{Point, Space};
use std::fmt;

/// Whichever of the schemes a sampler is.
#[derive(Debug, Clone, PartialEq)]
pub enum Sampler {
    /// [`Grid`]: every combination, then nothing.
    Grid(Grid),
    /// [`Random`]: uniform, looking at nothing.
    Random(Random),
    /// [`Halton`]: spread on purpose, one prime per knob.
    Halton(Halton),
    /// [`Sobol`]: spread on purpose, and without Halton's seam.
    Sobol(Sobol),
    /// [`Tpe`]: guided by what already worked.
    Tpe(Tpe),
}

impl Sampler {
    /// Where to look for the `trial`-th time, or `None` when there is nowhere left.
    /// In `seen`, **a score that is not there means the trial is still running**.
    pub fn ask(&self, space: &Space, trial: usize, seen: &[(Point, Option<f64>)]) -> Option<Point> {
        match self {
            Self::Grid(how) => how.ask(space, trial, seen),
            Self::Random(how) => how.ask(space, trial, seen),
            Self::Halton(how) => how.ask(space, trial, seen),
            Self::Sobol(how) => how.ask(space, trial, seen),
            Self::Tpe(how) => how.ask(space, trial, seen),
        }
    }
}

impl fmt::Display for Sampler {
    /// As text, which is the form that goes into the record of a run.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Grid(how) => write!(f, "grid:{}", how.steps),
            Self::Random(how) => write!(f, "random:{}", how.seed),
            Self::Halton(how) => write!(f, "halton:{}", how.seed),
            Self::Sobol(how) => write!(f, "sobol:{}", how.seed),
            Self::Tpe(how) => write!(
                f,
                "tpe:{}:startup:{}:candidates:{}:quantile:{}:seed:{}",
                how.goal, how.startup, how.candidates, how.quantile, how.seed
            ),
        }
    }
}
