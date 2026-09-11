//! Level 3: what is above one training run, which **has no type** — N runs are a
//! `for`. Everything here is indices and keys in, indices out and **never a
//! tensor**, which is what lets it be Rust while the loop stays in Python.
//!
//! `ask` is a function of the **index**, so a machine that claimed trial 7 from a
//! shared folder derives it without replaying six. [`Tpe`] is the exception.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod goal;
mod partition;
mod point;
mod pruner;
mod sampler;
mod samples;
mod space;

pub use goal::{Goal, GoalError};
pub use partition::{
    Fold, Grouped, KFold, Partition, PartitionError, Stratified, StratifiedGrouped, TimeSeries,
};
pub use point::{Point, Setting};
pub use pruner::{Patience, Percentile, Pruner, Reason, Threshold, Verdict};
pub use sampler::{Grid, Halton, KNOBS, Random, Sampler, Sobol, Tpe};
pub use samples::{Samples, SamplesError};
pub use space::{Dimension, ReadError, Space, SpaceError};
