//! One client's conversation with one broker, and the wires it has opened.
//!
//! **Ask eagerly, connect lazily**: asking costs tens of bytes and must happen
//! before the first node, since what gets packed depends on which hosts are the
//! same place; connecting costs a socket. And **two names for one place are one
//! wire** — enforced here, the only place that sees two hosts at once, or a worker
//! gets provisioned twice and the second catalog replaces the first.

use crate::{Ask, Embedded, Endpoint, Host, Needs, Path, Reply, Unanswered};
use somatize_core::{Codec, TransportError};
use somatize_fabric_wire::{Artifact, Worker};
use std::collections::BTreeMap;
use std::process::Command;
use std::sync::{Arc, Mutex, MutexGuard};

/// A client's side of one conversation with one broker.
pub struct Session {
    /// Who to ask.
    broker: Arc<Embedded>,
    /// Where each host turned out to be: one `Reach` per host per session.
    found: Mutex<BTreeMap<Host, Path>>,
    /// The wires already open, by path. Only what `Path::shared` agrees about.
    wires: Mutex<BTreeMap<Path, Arc<Worker>>>,
    /// Who writes down what would not otherwise cross. Every wire here gets it.
    codec: Option<Arc<dyn Codec>>,
}

impl Session {
    /// A session with this broker.
    pub fn with(broker: Arc<Embedded>) -> Self {
        Self {
            broker,
            found: Mutex::new(BTreeMap::new()),
            wires: Mutex::new(BTreeMap::new()),
            codec: None,
        }
    }

    /// Somebody who can write down what an opaque carries, shared by every wire.
    pub fn packing(mut self, codec: Arc<dyn Codec>) -> Self {
        self.codec = Some(codec);
        self
    }

    /// Where this host is, asking if nobody has. Public: deciding what to pack needs
    /// it before the run starts.
    pub fn find(&self, host: &Host) -> Result<Path, TransportError> {
        let mut found = locked(&self.found);
        if let Some(path) = found.get(host) {
            return Ok(path.clone());
        }
        // Not held across the ask: another host may be resolving at the same time.
        drop(found);

        self.broker.greet().map_err(|why| about(host, &why))?;
        let answer = self
            .broker
            .ask(&Ask::Reach {
                host: host.clone(),
                needs: Needs::default(),
            })
            .map_err(|why| about(host, &why))?;

        let path = match answer {
            Reply::Met { path, .. } => path,
            Reply::Unreachable(why) => return Err(TransportError::new(why)),
            Reply::Refused(why) => {
                return Err(TransportError::new(format!(
                    "the broker closed the session while looking for `{host}`: {why}"
                )));
            }
            other => {
                return Err(TransportError::new(format!(
                    "asked where `{host}` is, the broker answered {other:?}"
                )));
            }
        };

        found = locked(&self.found);
        // Whoever got here first wins, so two askers still agree about where `w1` is.
        Ok(found.entry(host.clone()).or_insert(path).clone())
    }

    /// The wire to this host, opened on the first work for it.
    pub fn wire(
        &self,
        host: &Host,
        carries: Option<(Artifact, String)>,
    ) -> Result<Arc<Worker>, TransportError> {
        let path = self.find(host)?;
        let shared = path.shared();

        if shared && let Some(worker) = locked(&self.wires).get(&path) {
            {
                let worker = Arc::clone(worker);
                // Another name for an open place: the artifact is the same by construction.
                if let Some((artifact, runtime)) = carries {
                    worker.offering(artifact, runtime)?;
                }
                return Ok(worker);
            }
        }

        let worker = Arc::new(self.open(host, &path, carries)?);
        if shared {
            locked(&self.wires).insert(path, Arc::clone(&worker));
        }
        Ok(worker)
    }

    /// A token equal for two hosts that share a wire, for whoever decides what to pack.
    pub fn wire_token(&self, host: &Host) -> Result<Vec<u8>, TransportError> {
        let path = self.find(host)?;
        let mut token = rmp_serde::to_vec(&path).map_err(|e| {
            TransportError::new(format!(
                "the broker's answer about `{host}` will not write: {e}"
            ))
        })?;
        if !path.shared() {
            token.push(0);
            token.extend_from_slice(host.as_str().as_bytes());
        }
        Ok(token)
    }

    /// Lets a rendezvous go. Best effort, like the message it sends.
    pub fn done(&self, host: &Host) {
        let _ = self.broker.done(host);
    }

    /// The wire that path calls for.
    fn open(
        &self,
        host: &Host,
        path: &Path,
        carries: Option<(Artifact, String)>,
    ) -> Result<Worker, TransportError> {
        let worker = match path {
            Path::Direct {
                endpoint: Endpoint::Address(addr),
            } => Worker::connect(addr).map_err(|e| {
                TransportError::new(format!(
                    "the broker says `{host}` is at {addr}, and nobody is listening there: {e}"
                ))
            })?,
            Path::Direct {
                endpoint: Endpoint::Command(argv),
            } => {
                let (program, rest) = argv.split_first().ok_or_else(|| {
                    TransportError::new(format!(
                        "the broker says `{host}` is a command with no program in it"
                    ))
                })?;
                let mut command = Command::new(program);
                command.args(rest);
                Worker::spawn(command).map_err(|e| {
                    TransportError::new(format!(
                        "the broker says `{host}` is `{}`, which would not start: {e}",
                        argv.join(" ")
                    ))
                })?
            }
            // In the message since the first version on purpose, so that the
            // day the negotiation picks one it is new behaviour and not a new
            // protocol.
            not_yet => {
                return Err(TransportError::new(format!(
                    "the broker put `{host}` {not_yet}, and this client only knows how to \
                     take the direct path so far; the other three arrive with the negotiation"
                )));
            }
        };

        let worker = match &self.codec {
            Some(codec) => worker.packing(Arc::clone(codec)),
            None => worker,
        };
        Ok(match carries {
            Some((artifact, runtime)) => worker.carrying(artifact, runtime),
            None => worker,
        })
    }
}

/// A poisoned lock is a panic somebody already heard about; what is under it is
/// still what it was.
fn locked<T>(what: &Mutex<T>) -> MutexGuard<'_, T> {
    match what.lock() {
        Ok(one) => one,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Whatever went wrong, said with the host in front of it: *the broker is not
/// answering* is not actionable, and *the broker is not answering about `w1`* is.
fn about(host: &Host, why: &Unanswered) -> TransportError {
    TransportError::new(format!("looking for `{host}`: {why}"))
}
