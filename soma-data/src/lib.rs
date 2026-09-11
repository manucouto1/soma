//! Where the data comes from, and what it is once it arrives.
//!
//! **A source is a node**, with no `Source` trait: being a node is the point, so
//! `.at()`, `.cached()`, the record and the figure all reach a dataset with nothing
//! written here.
//!
//! What the graph is handed is a **coordinate**, not a batch, because the input is
//! the one value a cache hashes by content. Measured, release build: 19 MB of
//! tensor costs **121 ms** every step, hit or miss; a [`Span`] costs **0,027 ms**.
//! `torch.save` is 1 ms/MB and sha256 2 ms/MB, so the answer is not a faster hash.
//!
//! Not here: **SQL**, since every driver worth using carries a runtime and `Store`
//! is synchronous on purpose.

mod frame;
mod ipc;
mod parquet;
mod span;

pub use frame::{Frame, FrameError};
pub use ipc::Ipc;
pub use parquet::{Parquet, ParquetError};
pub use span::{Span, SpanError};
