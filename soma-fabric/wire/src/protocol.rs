//! What the two sides say to each other, and in what order.
//!
//! ```text
//! → Hello { runtime, offering }        once per session
//! ← Ready                              "I have a catalog, go ahead"
//!   | Send                             "I do not have that artifact"
//!   | Refused(why)
//!
//! → Provision { bytes }                only if it answered Send
//! ← Ready | Refused(why)
//!
//! → Work { plan, input, known, keys, slice }                  n times
//! ← Saw(fact)                                                any number, and not the end
//!   | Done { last, produced, keys } | Failed(why)
//! ```
//!
//! `Saw` ends nothing, which is what makes a remote run watchable: between `Work`
//! and `Done` the client is already blocked on this socket. The `Hello` carries the
//! artifact's **name**, so asking *do you have it?* is forty bytes. MessagePack
//! through `serde`, measured against `postcard` (loses custom error messages) and
//! `bincode` (writes more). No version: both sides are the same `cargo build`.

use crate::{Label, Outcome};
use serde::{Deserialize, Serialize};
use somatize_core::{Checked, Fact, Graph, Keys, NodeId, Plan, Value};
use std::fmt;

/// What the client says. Not boxed: `Work` is the whole conversation and `Hello`
/// is sent once, so an allocation per message would buy nothing.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    /// Opens the session: who I am and what I would provision you with.
    Hello {
        /// How the client identifies itself; opaque here, read by the `Provision`.
        runtime: String,
        /// The name of the artifact I bring. `None` means you already have your catalog.
        offering: Option<Label>,
    },
    /// Here is the artifact, since you asked for it.
    Provision {
        /// The bytes. Nobody here looks at them.
        bytes: Vec<u8>,
    },
    /// Execute this.
    Work {
        /// What gets executed.
        plan: Plan,
        /// The graph's input.
        input: Value,
        /// What the client produced that this plan reads and does not produce.
        known: Vec<(NodeId, Value)>,
        /// What each of those is called, so the chain of keys does not stop at the wire.
        keys: Vec<(NodeId, Keys)>,
        /// The slice's nodes, whole, but for what executes them. Already checked.
        slice: Graph<Checked>,
    },
}

/// What the worker answers.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Answer {
    /// Ready to work.
    Ready,
    /// I do not have that artifact: send it to me.
    Send,
    /// No, and here is why. Of the session, not a job: after this there is no more.
    Refused(String),
    /// Done, with what it produced.
    Done(Outcome),
    /// What you sent failed over there. Text, so whoever launched it can read it.
    Failed(String),
    /// Something happened over there and the work is not over — the only non-terminal
    /// answer. Last in the enum on purpose: the variant's index goes on the wire.
    Saw(Fact),
}

impl Request {
    /// This message in bytes. Fails if some value cannot leave this process.
    pub fn to_bytes(&self) -> Result<Vec<u8>, MessageError> {
        if let Request::Work { input, known, .. } = self {
            travelling(std::iter::once(input).chain(known.iter().map(|(_, value)| value)))?;
        }
        write(&Sending::from(self))
    }

    /// And back from them.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, MessageError> {
        read::<Received>(bytes).map(Request::from)
    }
}

impl Answer {
    /// This message in bytes. Fails if something produced there cannot come back.
    pub fn to_bytes(&self) -> Result<Vec<u8>, MessageError> {
        if let Answer::Done(outcome) = self {
            travelling(
                std::iter::once(&outcome.last)
                    .chain(outcome.produced.iter().map(|(_, value)| value)),
            )?;
        }
        write(self)
    }

    /// And back from them.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, MessageError> {
        read(bytes)
    }
}

/// That every one of these can leave the process.
fn travelling<'v>(values: impl Iterator<Item = &'v Value>) -> Result<(), MessageError> {
    match values.into_iter().all(Value::travels) {
        true => Ok(()),
        false => Err(MessageError::Opaque),
    }
}

fn write<T: Serialize>(what: &T) -> Result<Vec<u8>, MessageError> {
    rmp_serde::to_vec(what).map_err(|e| MessageError::Malformed(e.to_string()))
}

/// Reads one message; leftovers are as suspicious as missing bytes.
fn read<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, MessageError> {
    let mut rest = bytes;
    let what: T =
        rmp_serde::from_read(&mut rest).map_err(|e| MessageError::Malformed(e.to_string()))?;
    match rest.len() {
        0 => Ok(what),
        left => Err(MessageError::Malformed(format!(
            "{left} bytes left over at the end"
        ))),
    }
}

/// A mirror of [`Request`] so sending copies nothing. **The variants stay in the
/// same order**, since what goes on the wire is the index.
#[allow(clippy::large_enum_variant)]
#[derive(Serialize)]
enum Sending<'a> {
    Hello {
        runtime: &'a str,
        offering: Option<&'a Label>,
    },
    Provision {
        bytes: &'a [u8],
    },
    Work {
        plan: &'a Plan,
        input: &'a Value,
        known: &'a [(NodeId, Value)],
        keys: &'a [(NodeId, Keys)],
        slice: &'a Graph<Checked>,
    },
}

#[allow(clippy::large_enum_variant)]
#[derive(Deserialize)]
enum Received {
    Hello {
        runtime: String,
        offering: Option<Label>,
    },
    Provision {
        bytes: Vec<u8>,
    },
    Work {
        plan: Plan,
        input: Value,
        known: Vec<(NodeId, Value)>,
        keys: Vec<(NodeId, Keys)>,
        slice: Graph<Checked>,
    },
}

impl<'a> From<&'a Request> for Sending<'a> {
    fn from(request: &'a Request) -> Self {
        match request {
            Request::Hello { runtime, offering } => Sending::Hello {
                runtime,
                offering: offering.as_ref(),
            },
            Request::Provision { bytes } => Sending::Provision { bytes },
            Request::Work {
                plan,
                input,
                known,
                keys,
                slice,
            } => Sending::Work {
                plan,
                input,
                known,
                keys,
                slice,
            },
        }
    }
}

impl From<Received> for Request {
    fn from(received: Received) -> Self {
        match received {
            Received::Hello { runtime, offering } => Request::Hello { runtime, offering },
            Received::Provision { bytes } => Request::Provision { bytes },
            Received::Work {
                plan,
                input,
                known,
                keys,
                slice,
            } => Request::Work {
                plan,
                input,
                known,
                keys,
                slice,
            },
        }
    }
}

/// Why a message could not be put on the wire, or taken off it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MessageError {
    /// A [`Value::Opaque`] cannot leave its process.
    Opaque,
    /// These bytes are not the ones that were written.
    Malformed(String),
}

impl fmt::Display for MessageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Opaque => f.write_str(
                "an opaque value does not cross to another process: what it carries only \
                 exists in this one. If it has to travel, take it out of `Opaque` and send \
                 it as data",
            ),
            Self::Malformed(why) => write!(f, "these are not the bytes that were written: {why}"),
        }
    }
}

impl std::error::Error for MessageError {}
