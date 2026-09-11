//! How a pair of endpoints ends up talking, once introduced.
//!
//! Four variants cheapest first, and all four here while only two can be answered:
//! adding a rung later would change `Reply::Met`, and a message that changes is a
//! version that changes for everybody. `Direct` means a duplex byte stream, not a
//! TCP address — a child spoken to over pipes is the same path.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

/// How two endpoints reach each other. Cheapest first.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Path {
    /// Both ends are this process, so the value is passed. **Never inferred**: working
    /// it out by comparing addresses would quietly undo the GIL's reason for a worker.
    InProcess {
        /// Where the client finds it, in a registry only the client has.
        slot: SlotId,
    },
    /// Both ends see the same filesystem: a path is written and read.
    Mount {
        /// The directory both ends agree they can see, once probing says so.
        dir: PathBuf,
    },
    /// The two ends speak directly, over a socket or a child's pipes, broker gone.
    Direct {
        /// How to obtain the stream.
        endpoint: Endpoint,
    },
    /// Neither can reach the other, so bytes stream through the broker.
    Relayed {
        /// Which stream through the relay this pair was given.
        session: SessionId,
    },
}

/// How a direct stream is obtained: two ways to the same thing, not two paths.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Endpoint {
    /// A worker that was already standing: `"node3:7000"`.
    Address(String),
    /// A worker started here as a child. A whole `argv`, since whoever stands one up
    /// decides its name, environment, and whether it goes inside an `srun`.
    Command(Vec<String>),
}

/// Where the client finds something already standing in its own process. Opaque,
/// and meaningless anywhere else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SlotId(pub u64);

/// Which relayed stream a pair was given. A string, and the day there is a real
/// relay it has to be unguessable: holding one is what lets you attach.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SessionId(pub String);

impl Path {
    /// Whether two hosts on this path are one place, and so share one catalog. An
    /// address is an identity; a command is not, and running it twice gives two.
    pub fn shared(&self) -> bool {
        !matches!(
            self,
            Path::Direct {
                endpoint: Endpoint::Command(_)
            }
        )
    }
}

impl fmt::Display for SlotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "slot {}", self.0)
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl fmt::Display for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Address(addr) => f.write_str(addr),
            Self::Command(argv) => f.write_str(&argv.join(" ")),
        }
    }
}

impl fmt::Display for Path {
    /// Named the way a reader would say it: these end up in the record and in errors.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InProcess { slot } => write!(f, "in this process, {slot}"),
            Self::Mount { dir } => write!(f, "over the mount at {}", dir.display()),
            Self::Direct { endpoint } => write!(f, "straight to {endpoint}"),
            Self::Relayed { session } => write!(f, "relayed, session {session}"),
        }
    }
}
