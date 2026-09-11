//! What names a node's output before it exists.
//!
//! A Merkle hash over the **recipe** — identity, declaration, state, and the
//! keys above — so only a root hashes content and a key is known before
//! anything runs. The core computes none: they arrive from a `Keeper`.

use std::fmt;

/// What a node's output is called. Text, because it ends up in logs and errors.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct Key(String);

impl Key {
    /// A key somebody else computed. Only a `Keeper` should call it.
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    /// As text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// One name, or one per item — which is what a [`.mapped()`](crate::Graph::mapped)
/// node produces, so a new document among a thousand runs alone.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Keys {
    /// The output is one thing and has one name.
    One(Key),
    /// The output is a list, each item named on its own, in order.
    PerItem(Vec<Key>),
}

impl Keys {
    /// The one name, if there is one. `None` for a list of them.
    pub fn one(&self) -> Option<&Key> {
        match self {
            Self::One(key) => Some(key),
            Self::PerItem(_) => None,
        }
    }

    /// Every name in it, in order.
    pub fn each(&self) -> &[Key] {
        match self {
            Self::One(key) => std::slice::from_ref(key),
            Self::PerItem(keys) => keys,
        }
    }
}

impl fmt::Display for Keys {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::One(key) => key.fmt(f),
            Self::PerItem(keys) => write!(f, "{} items", keys.len()),
        }
    }
}
