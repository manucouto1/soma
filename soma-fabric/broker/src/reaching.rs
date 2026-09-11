//! One host, reached through a broker, standing in the engine's `Transport` hole.
//!
//! The connection waits until somebody sends work: a graph names hosts a run may
//! never reach, so an unreachable one fails when it is needed rather than when it
//! is named. An artifact is only *staged* here; the bytes move inside the wire's
//! own greeting.

use crate::{Host, Session};
use somatize_core::{Cargo, Outcome, Plan, Transport, TransportError, Watcher};
use somatize_fabric_wire::{Artifact, Worker};
use std::sync::{Arc, Mutex, MutexGuard};

/// One host, reached through a broker.
pub struct Reaching {
    /// The conversation this host is reached through, shared by every host of a run.
    session: Arc<Session>,
    /// The name the graph gave it, which every message about this rendezvous names.
    host: Host,
    /// What to provision the far side with, staged until there is a wire.
    carries: Mutex<Option<(Artifact, String)>>,
    /// The wire, once there is one. Locked: a wave's branches arrive together and the
    /// first through opens it.
    open: Mutex<Option<Arc<Worker>>>,
}

impl Reaching {
    /// A host connected to through this session when somebody needs it.
    pub fn new(session: Arc<Session>, host: Host) -> Self {
        Self {
            session,
            host,
            carries: Mutex::new(None),
            open: Mutex::new(None),
        }
    }

    /// The name this reaches.
    pub fn host(&self) -> &Host {
        &self.host
    }

    /// What to provision the far side with, before the first job. It only receives it
    /// if it asks: the wire announces a name and sends bytes on request.
    pub fn offering(
        &self,
        artifact: Artifact,
        runtime: impl Into<String>,
    ) -> Result<(), TransportError> {
        let open = locked(&self.open);
        if let Some(worker) = open.as_ref() {
            // Open session: the wire owns this rule, and the refusal to swap live state.
            return worker.offering(artifact, runtime);
        }
        drop(open);

        let mut carries = locked(&self.carries);
        // Nothing has greeted yet, so replacing is free and the same one twice is nothing.
        match carries.as_ref() {
            Some((already, _)) if already.id == artifact.id => Ok(()),
            _ => {
                *carries = Some((artifact, runtime.into()));
                Ok(())
            }
        }
    }

    /// The wire to this host, opening it if this is the first work for it.
    fn wire(&self) -> Result<Arc<Worker>, TransportError> {
        let mut open = locked(&self.open);
        if let Some(worker) = open.as_ref() {
            return Ok(Arc::clone(worker));
        }
        let worker = self
            .session
            .wire(&self.host, locked(&self.carries).clone())?;
        *open = Some(Arc::clone(&worker));
        Ok(worker)
    }
}

impl Transport for Reaching {
    /// The connection on the first call, then the wire's dispatch behind an `Arc`.
    fn dispatch(
        &self,
        plan: &Plan,
        cargo: &Cargo<'_>,
        seen: Option<&dyn Watcher>,
    ) -> Result<Outcome, TransportError> {
        self.wire()?.dispatch(plan, cargo, seen)
    }
}

impl Drop for Reaching {
    /// Lets the rendezvous go, if one was taken. A failure is swallowed: a run that
    /// finished is not a run to report an error from.
    fn drop(&mut self) {
        if locked(&self.open).is_some() {
            self.session.done(&self.host);
        }
    }
}

fn locked<T>(what: &Mutex<T>) -> MutexGuard<'_, T> {
    match what.lock() {
        Ok(one) => one,
        Err(poisoned) => poisoned.into_inner(),
    }
}
