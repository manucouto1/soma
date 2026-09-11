//! The contract for what a node executes. Just the one.
//!
//! A node is a function: a [`Value`] in, a [`Value`] out. What it needs from the
//! world it **calls**; what is injected instead arrives through [`Ctx`].

use crate::{Device, IntoGraph, Value};

/// Something a node knows how to do. [`IntoGraph`] so an unsomatized node fails
/// where it is declared; `Send + Sync` because a Python `Graph` is a pyclass.
pub trait Node: IntoGraph + Send + Sync {
    /// Runs it to the end on what arrived along the edges.
    fn forward(&self, input: &Value, ctx: &Ctx<'_>) -> Result<Value, NodeError>;
}

/// What a node knows beyond its input. A type, so adding to it is additive.
#[derive(Debug, Clone, Copy)]
pub struct Ctx<'a> {
    /// Where it was said to run, as information: the node is what obeys.
    pub device: Option<&'a Device>,
}

/// What a node can answer when it cannot advance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeError(String);

impl NodeError {
    /// A failure described by a message.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// The message.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for NodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NodeError {}
