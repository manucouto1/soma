//! Who hashes and who keeps: a hole, because hashing is `sha256` and keeping is
//! a directory, and the core has no dependencies.

use crate::{Key, Value};
use std::fmt;

/// Hashes recipes and keeps what they name.
pub trait Keeper: Send + Sync {
    /// A key by content, which only a root needs. `None` if it cannot travel.
    fn key_of(&self, value: &Value) -> Option<Key>;

    /// One key out of a recipe's parts, which must stay apart when joined.
    fn combine(&self, parts: &[&str]) -> Key;

    /// What is kept under each, in order. In batch: one question per item is a trip.
    fn recall(&self, keys: &[&Key]) -> Result<Vec<Option<Kept>>, KeeperError>;

    /// Whether each is kept, without reading it. The default reads, so whoever
    /// can answer by name alone should say so.
    fn present(&self, keys: &[&Key]) -> Result<Vec<bool>, KeeperError> {
        Ok(self
            .recall(keys)?
            .into_iter()
            .map(|kept| kept.is_some())
            .collect())
    }

    /// Keeps this, with what goes beside it: the code's fingerprint, above all.
    fn keep(&self, key: &Key, value: &Value, meta: &[(&str, &str)]) -> Result<(), KeeperError>;
}

/// Something kept, on the way back: the value and what was said beside it.
#[derive(Debug, Clone, PartialEq)]
pub struct Kept {
    /// What was kept.
    pub value: Value,
    /// What was said beside it, in the order it was said.
    pub meta: Vec<(String, String)>,
}

/// Why something could not be kept, or found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeeperError(String);

impl KeeperError {
    /// A failure described by a message.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// The message.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for KeeperError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for KeeperError {}
