//! A graph, from Python: what exists and what implements it, plus the two
//! translations every call needs — a Python object seen as a `Node`, and a value
//! crossing in either direction.

mod node;
mod structure;
mod value;

pub use node::{PyCtx, PyNode};
pub use structure::PyGraph;
pub use value::{PyOpaque, from_py, to_be_kept, to_py};
