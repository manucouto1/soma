//! Who turns an artifact into a catalog: the hole this crate leaves so as not to
//! learn what a `cloudpickle` is.
//!
//! `accepts` exists because a pickled object can only be rebuilt by an interpreter
//! close enough to the one that pickled it — with a different one cloudpickle
//! returns a `__dict__` and the failure surfaces as `'dict' is not callable`.

use crate::Catalog;
use std::fmt;

/// Knows how to turn an artifact into a catalog.
pub trait Provision: Send + Sync {
    /// Whether a client identifying itself this way can provision this worker. The
    /// `kind` matters: serialized objects demand a close match, names almost nothing.
    fn accepts(&self, runtime: &str, kind: &str) -> Result<(), ProvisionError>;

    /// What this artifact yields.
    fn provide(&self, kind: &str, bytes: &[u8]) -> Result<Provisioned, ProvisionError>;
}

/// What comes out of an artifact: the implementations.
pub struct Provisioned {
    /// Who executes each node.
    pub catalog: Catalog,
}

impl Provisioned {
    /// An artifact's implementations, unpacked.
    pub fn new(catalog: Catalog) -> Self {
        Self { catalog }
    }
}

/// Why a worker will not let itself be provisioned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProvisionError {
    /// The client and the worker cannot understand each other.
    Incompatible {
        /// How the client identified itself.
        client: String,
        /// And what there is on this side.
        worker: String,
    },
    /// A kind of artifact this worker cannot interpret.
    UnknownKind(String),
    /// It knew how to interpret it and could not.
    Broken(String),
}

impl fmt::Display for ProvisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Incompatible { client, worker } => write!(
                f,
                "this worker runs `{worker}` and the client `{client}`: what was \
                 serialized there cannot be rebuilt here"
            ),
            Self::UnknownKind(kind) => {
                write!(f, "this worker cannot interpret a `{kind}` artifact")
            }
            Self::Broken(why) => write!(f, "the artifact could not be opened: {why}"),
        }
    }
}

impl std::error::Error for ProvisionError {}
