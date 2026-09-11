//! Carrying a slice of plan to another process, and bringing back what it
//! produced. Outside the core because pipes, child processes and a byte format
//! are three things a core has no business knowing.
//!
//! ```ignore
//! // A. the worker brings its own catalog — same code on both sides
//! let w = Worker::spawn(Command::new("./my-worker"))?;   // there: Serving::own(&c).over_stdin()
//!
//! // B. the worker starts empty and the client provisions it
//! let w = Worker::connect("node3:7000")?                 // there: Serving::provisioned(&p).listen(addr)
//!     .carrying(Artifact::new("pickle", "sha256:abc…", bytes),
//!               "cpython-3.13/cloudpickle-3.1");
//! ```
//!
//! A when you control the infrastructure, B when you do not. What never crosses:
//! the catalog itself, the environment, and an opaque value.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod artifact;
mod catalog;
mod frame;
mod machine;
mod protocol;
mod provision;
mod serve;
mod worker;

pub use artifact::{Artifact, Label};
pub use catalog::Catalog;
pub use machine::{Machine, filed};
pub use protocol::{Answer, MessageError, Request};
pub use provision::{Provision, ProvisionError, Provisioned};
pub use serve::Serving;
pub use worker::Worker;

// Part of the protocol's vocabulary, so implementors need it.
pub use somatize_core::Outcome;
