//! Which process a node runs in: a **name**, not an address, so the same graph
//! runs on another cluster unedited and whoever executes decides what it means.
//!
//! Not an enum, unlike [`Device`](crate::Device): there is no list to close.

use std::fmt;

/// The name of the process where a node runs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct Host(String);

impl Host {
    /// A host by its name.
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// The name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for Host {
    fn from(name: &str) -> Self {
        Self(name.to_string())
    }
}

impl From<String> for Host {
    fn from(name: String) -> Self {
        Self(name)
    }
}

impl fmt::Display for Host {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
