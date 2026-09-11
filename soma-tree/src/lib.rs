//! What an edit did to a graph, said before anybody runs it, and what somebody
//! was trying to find out.
//!
//! Nothing here holds a graph: it is Python, lives as long as the probe's
//! process, and what crosses back is a [`snapshot::Snapshot`].

pub mod bench;
pub mod data;
pub mod findings;
pub mod journal;
pub mod moves;
pub mod reasoning;
pub mod revision;
pub mod snapshot;
pub mod trials;
pub mod walk;
