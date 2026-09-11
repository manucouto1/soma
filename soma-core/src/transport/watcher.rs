//! Who is told what happened: a hole, injected like a [`Keeper`](crate::Keeper).
//!
//! Emitting is synchronous and delivering is the implementor's, because an
//! `async` here would be `async` in every caller of the engine. A
//! [`Wave`](crate::Plan::Wave) calls it from several threads, so facts do not
//! arrive in the order they happened. There is one, and fanning out is not the
//! core's either.

use crate::Fact;

/// Told what happened, as it happens.
pub trait Watcher: Send + Sync {
    /// One fact. It cannot fail: a run has no useful answer to a log that did not
    /// write.
    fn saw(&self, fact: &Fact);
}
