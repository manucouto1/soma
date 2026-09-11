//! The rendezvous: turning the name a graph gave a host into a way of reaching it.
//!
//! A client always talks to a broker; what changes between having a platform, a
//! head node, or neither is **which** one, which is a URL. No second code path.
//!
//! **Control and cargo go by different routes**: a rendezvous is tens of bytes once
//! per host, while the wire next door carries activations. That is why an embedded
//! broker can be a thread with real serialized messages and cost nothing.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod embedded;
mod path;
mod protocol;
mod reaching;
mod session;

pub use embedded::{Embedded, Unanswered};
pub use path::{Endpoint, Path, SessionId, SlotId};
pub use protocol::{Ask, Identity, Needs, PROTOCOL, Reply, Unreadable};
pub use reaching::Reaching;
pub use session::Session;

// This conversation's subject: whoever answers holds the type the engine placed.
pub use somatize_core::Host;
