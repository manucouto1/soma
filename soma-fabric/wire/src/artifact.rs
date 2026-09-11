//! What an empty worker is provisioned with, and this crate never looks inside —
//! that is the `Provision`'s business.
//!
//! The `id` is set by whoever produces it: without interpreting the content there
//! is no criterion for when two artifacts are the same one.

/// What turns an empty worker into one that can execute your graph.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Artifact {
    /// How it must be interpreted. Text, since the vocabulary is the `Provision`'s.
    pub kind: String,
    /// Which one it is, so it is not sent twice. Set by whoever produces it.
    pub id: String,
    /// What it is. Nobody here looks at it.
    pub bytes: Vec<u8>,
}

impl Artifact {
    /// An artifact of this kind, with this identity and these bytes.
    pub fn new(kind: impl Into<String>, id: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self {
            kind: kind.into(),
            id: id.into(),
            bytes,
        }
    }

    /// How it announces itself before being sent: kind and identity, without the weight.
    pub fn label(&self) -> Label {
        Label {
            kind: self.kind.clone(),
            id: self.id.clone(),
        }
    }
}

/// What an artifact is called, without the artifact.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Label {
    /// How it must be interpreted.
    pub kind: String,
    /// Which one it is.
    pub id: String,
}
