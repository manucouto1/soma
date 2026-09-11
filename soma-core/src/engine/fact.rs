//! What happened while a plan ran: the engine's vocabulary, and facts only —
//! whether 400 ms is slow is an opinion, and it lives elsewhere.
//!
//! Each level keeps its own vocabulary and they meet in the record, not in Rust,
//! through [`Fact::flattened`]. Every measurement is a [`Duration`] and never an
//! instant, because two wall clocks disagree.

use crate::{Device, Host, Key, NodeId};
use std::time::Duration;

/// One thing the engine saw.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Fact {
    /// A node was advanced, and answered.
    Ran {
        /// Which one.
        node: NodeId,
        /// How long after the run started it began — of its own slice, if remote.
        began: Duration,
        /// How long its `forward` took, all of it.
        took: Duration,
        /// Where it was told to run, if it was told.
        device: Option<Device>,
    },
    /// A node did not answer. Emitted before the run stops, so a watcher hears it.
    Failed {
        /// Which one.
        node: NodeId,
        /// What it said.
        why: String,
    },
    /// Not run because nobody needed it — a fact, since an absence says nothing.
    Spared {
        /// Which one.
        node: NodeId,
    },
    /// Not advanced: what it would produce was already kept under that name.
    Recalled {
        /// Which one.
        node: NodeId,
        /// The name it was found under.
        key: Key,
    },
    /// A node ran and what it produced was written down.
    Kept {
        /// Which one.
        node: NodeId,
        /// The name it was written under.
        key: Key,
    },
    /// A mapped node, item by item: it runs the new ones and reads the rest back.
    Items {
        /// Which one.
        node: NodeId,
        /// How many items it was given.
        of: usize,
        /// How many of them did not have to be computed.
        recalled: usize,
    },
    /// A slice crossed to another machine; `took` is the whole round trip.
    Left {
        /// Whose machine.
        host: Host,
        /// How long after this run started it left.
        began: Duration,
        /// How long the round trip took.
        took: Duration,
    },
    /// What happened over there. Recursive, so a third host still says where.
    Elsewhere {
        /// Whose machine.
        host: Host,
        /// What it saw there.
        saw: Box<Fact>,
    },
    /// Another level spoke, already flat: a carrier, so the core learns no word.
    Said {
        /// What kind it is, which is what it is written down as.
        kind: String,
        /// Its fields, text to text, already written.
        pairs: Vec<(String, String)>,
    },
    /// It is over. From [`run`](crate::Executor::run) only — a slice is not a
    /// `forward` — so a writer knows where a record ends.
    Finished {
        /// How long all of it took.
        took: Duration,
    },
    /// Or it is over because of this: the other terminal fact.
    Broke {
        /// What stopped it.
        why: String,
    },
}

impl Fact {
    /// This fact as a name and text-to-text fields, which is how it is written.
    /// [`Fact::Elsewhere`] becomes a `host` field, so a reader gets columns.
    pub fn flattened(&self) -> (&str, Vec<(String, String)>) {
        match self {
            Self::Ran {
                node,
                began,
                took,
                device,
            } => {
                let mut said = vec![
                    ("node".into(), node.to_string()),
                    began_us(began),
                    took_us(took),
                ];
                if let Some(device) = device {
                    said.push(("device".into(), device.to_string()));
                }
                ("ran", said)
            }
            Self::Failed { node, why } => (
                "failed",
                vec![
                    ("node".into(), node.to_string()),
                    ("why".into(), why.clone()),
                ],
            ),
            Self::Spared { node } => ("spared", vec![("node".into(), node.to_string())]),
            Self::Recalled { node, key } => (
                "recalled",
                vec![
                    ("node".into(), node.to_string()),
                    ("key".into(), key.to_string()),
                ],
            ),
            Self::Kept { node, key } => (
                "kept",
                vec![
                    ("node".into(), node.to_string()),
                    ("key".into(), key.to_string()),
                ],
            ),
            Self::Items { node, of, recalled } => (
                "items",
                vec![
                    ("node".into(), node.to_string()),
                    ("of".into(), of.to_string()),
                    ("recalled".into(), recalled.to_string()),
                ],
            ),
            Self::Left { host, began, took } => (
                "left",
                vec![
                    ("host".into(), host.to_string()),
                    began_us(began),
                    took_us(took),
                ],
            ),
            Self::Said { kind, pairs } => (kind.as_str(), pairs.clone()),
            Self::Elsewhere { host, saw } => {
                let (kind, mut said) = saw.flattened();
                // Last, so two machines leave the route in order.
                said.push(("host".into(), host.to_string()));
                (kind, said)
            }
            Self::Finished { took } => ("finished", vec![took_us(took)]),
            Self::Broke { why } => ("broke", vec![("why".into(), why.clone())]),
        }
    }

    /// Whether it ends a run, so a writer need not know the vocabulary.
    pub fn ends_a_run(&self) -> bool {
        matches!(self, Self::Finished { .. } | Self::Broke { .. })
    }
}

/// A duration as whole microseconds, since this is text people read and parse.
fn took_us(took: &Duration) -> (String, String) {
    ("took_us".into(), took.as_micros().to_string())
}

/// Where it sat on the run's timeline, which is what makes a gantt possible.
fn began_us(began: &Duration) -> (String, String) {
    ("began_us".into(), began.as_micros().to_string())
}
