mod decompose;
mod distribute;
mod execution;
mod fact;
mod shape;

pub use self::execution::{Executor, FINGERPRINT, INPUT, NODE, OURS, RunError};
pub use self::fact::Fact;
pub use self::shape::{CompileError, Destination, Plan, Step};
