//! What a client and a broker say to each other, and in what order. Not `Request`
//! and `Answer`: a client holds both conversations at once.
//!
//! ```text
//! → Hello { protocol, who }            once per session
//! ← Welcome { protocol } | Refused(why)
//!
//! → Reach { host, needs }              once per host
//! ← Met { path, good_for } | Unreachable(why)
//!
//! → Done { host }                      lets the rendezvous go
//! ```
//!
//! The point is the first field of the first message: unlike the wire, the two
//! sides are not the same build. **Exact match**, never guessing at half a
//! stranger's vocabulary. MessagePack writes positionally, so adding a field is a
//! version bump. `who` and `good_for` are `None` here: they exist so the
//! platform's policy adds policy and not mechanism.

use crate::Path;
use serde::{Deserialize, Serialize};
use somatize_core::Host;
use std::fmt;
use std::time::Duration;

/// The version this binary speaks. One for the conversation, not one per message.
pub const PROTOCOL: u16 = 1;

/// What the client says.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Ask {
    /// Opens the session: which vocabulary I speak, and who I claim to be.
    Hello {
        /// Always [`PROTOCOL`], first field of the first message: the one thing a binary
        /// that disagrees about everything else must still read.
        protocol: u16,
        /// Who is asking, for whoever has a policy. Named `who` because `as` is a keyword.
        who: Option<Identity>,
    },
    /// Introduce me to this host, by the name the graph gave it.
    Reach {
        /// The name the graph gave it.
        host: Host,
        /// What this slice needs of whoever runs it.
        needs: Needs,
    },
    /// I am done with this host. Here so the platform can tell an ended session from
    /// a dead one, which is metering rather than politeness.
    Done {
        /// Which one.
        host: Host,
    },
}

/// What the broker answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reply {
    /// The session is open, and this is the vocabulary I speak.
    Welcome {
        /// Mine, so a mismatch can be reported with both numbers in it.
        protocol: u16,
    },
    /// No session, and here is why: after this there is no conversation.
    Refused(String),
    /// You two have been introduced. Go and talk; I am out of it.
    Met {
        /// How to reach them.
        path: Path,
        /// How long the rendezvous is good for, from when you read it. A **duration**: a
        /// wall-clock instant stamped elsewhere would expire in the past.
        good_for: Option<Duration>,
    },
    /// That host cannot be reached. The session survives it.
    Unreachable(String),
}

/// Who is asking. A string this crate never looks inside, like the wire's `runtime`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Identity(pub String);

/// What a slice needs of whoever runs it. **Empty and named**, so the day it fills
/// `Reach` does not change shape.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Needs {}

impl Ask {
    /// A greeting from this binary, claiming nothing.
    pub fn hello() -> Self {
        Self::Hello {
            protocol: PROTOCOL,
            who: None,
        }
    }

    /// A greeting from this binary, claiming to be somebody.
    pub fn hello_as(who: Identity) -> Self {
        Self::Hello {
            protocol: PROTOCOL,
            who: Some(who),
        }
    }

    /// This message in bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Unreadable> {
        write(self)
    }

    /// And back from them.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Unreadable> {
        read(bytes)
    }
}

impl Reply {
    /// This message in bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Unreadable> {
        write(self)
    }

    /// And back from them.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Unreadable> {
        read(bytes)
    }

    /// The answer to a greeting, naming **both** numbers on a refusal. Here, so three
    /// brokers are not three chances to write `>=` and accept a stranger.
    pub fn to_greeting(spoken: u16) -> Self {
        match spoken == PROTOCOL {
            true => Self::Welcome { protocol: PROTOCOL },
            false => Self::Refused(format!(
                "this broker speaks version {PROTOCOL} of the protocol and the client speaks \
                 {spoken}; there is no half of a vocabulary worth guessing at, so upgrade \
                 whichever of the two is behind"
            )),
        }
    }
}

fn write<T: Serialize>(what: &T) -> Result<Vec<u8>, Unreadable> {
    rmp_serde::to_vec(what).map_err(|e| Unreadable(e.to_string()))
}

/// Reads one message; leftovers are as suspicious as missing bytes.
fn read<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, Unreadable> {
    let mut rest = bytes;
    let what: T = rmp_serde::from_read(&mut rest).map_err(|e| Unreadable(e.to_string()))?;
    match rest.len() {
        0 => Ok(what),
        left => Err(Unreadable(format!("{left} bytes left over at the end"))),
    }
}

/// These bytes are not the ones that were written. A struct, since nothing in this
/// conversation carries a value and there is one way to fail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unreadable(String);

impl Unreadable {
    /// What went wrong.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Unreadable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "these are not the bytes that were written: {}", self.0)
    }
}

impl std::error::Error for Unreadable {}
