//! The unit test binary, one `mod` per module of `src/`.
//!
//! Outside `src/` on purpose: another crate, so it leans on nothing private.

mod goal;
mod invariants;
mod partition;
mod point;
mod pruner;
mod sampler;
mod samples;
mod space;
