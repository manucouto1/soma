//! What identifies some bytes: their content.

use sha2::{Digest as _, Sha256};
use std::fmt;

/// The identity of some bytes, as `sha256:` and hex. The prefix allows another
/// algorithm the day one is needed.
#[derive(
    Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct Digest(String);

/// Text that says the same thing in every process, which a declaration needs.
impl somatize_core::Declare for Digest {
    fn declared(&self) -> String {
        self.0.clone()
    }
}

impl Digest {
    /// What identifies these bytes.
    pub fn of(bytes: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        Self(format!("sha256:{:x}", hasher.finalize()))
    }

    /// A digest someone else computed: an artifact's id, a key read from a record.
    pub fn parse(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    /// As text.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// How it splits into a directory and a file. From the **hash**, not the whole
    /// string, or every digest lands in `sh/`. Public: a bucket lays it out the same.
    pub fn path(&self) -> (String, String) {
        let hash = flatten(self.0.rsplit(':').next().unwrap_or(&self.0));
        let head = hash.get(..2).unwrap_or(hash.as_str()).to_string();
        (head, flatten(&self.0))
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Whatever a caller invented, as something a filesystem takes.
fn flatten(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}
