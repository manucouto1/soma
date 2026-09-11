//! Who keeps what is worth keeping. The hole.

use crate::Digest;
use std::fmt;

/// What you want remembered about something stored, in order. Text: the vocabulary
/// is the caller's.
pub type Meta = Vec<(String, String)>;

/// A name, what it points at, and what was said about it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Bound {
    /// What it is called: a cache key, an artifact's id.
    pub name: String,
    /// The bytes it points at.
    pub digest: Digest,
    /// What the caller wanted to remember.
    pub meta: Meta,
    /// When it was bound. Stamped here: a store you cannot sort by time is one you
    /// cannot explore.
    pub when: u64,
}

/// Keeps bytes by their content, and names that point at them.
pub trait Store: Send + Sync {
    /// Saves these bytes. Saving the same ones twice is the same as saving them
    /// once — that is what content addressing is for.
    fn put(&self, bytes: &[u8]) -> Result<Digest, StoreError>;

    /// The bytes, if they are here.
    fn get(&self, digest: &Digest) -> Result<Option<Vec<u8>>, StoreError>;

    /// Points a name at some bytes. Binding it again replaces: a name is the question.
    fn bind(&self, name: &str, digest: &Digest, meta: Meta) -> Result<(), StoreError>;

    /// Points a name at some bytes only if nobody has: how work is handed out. On the
    /// trait with no default — `resolve` then `bind` is a race with a doc comment on it.
    fn claim(&self, name: &str, digest: &Digest, meta: Meta) -> Result<bool, StoreError>;

    /// What that name points at, if anything.
    fn resolve(&self, name: &str) -> Result<Option<Bound>, StoreError>;

    /// The same for many at once, in order: a cache working item by item asks thousands,
    /// which is thousands of round trips unless it is one call. The default is the loop.
    fn resolve_many(&self, names: &[&str]) -> Result<Vec<Option<Bound>>, StoreError> {
        names.iter().map(|name| self.resolve(name)).collect()
    }

    /// The same for the bytes.
    fn get_many(&self, digests: &[&Digest]) -> Result<Vec<Option<Vec<u8>>>, StoreError> {
        digests.iter().map(|digest| self.get(digest)).collect()
    }

    /// Everything bound here, by a scan: the records are the truth and an index is
    /// derived from them.
    fn bound(&self) -> Result<Vec<Bound>, StoreError>;
}

/// One record in the JSON it is kept as, readable with `cat`. Here, because it is
/// what makes a directory and a bucket the same store.
pub(crate) fn record(name: &str, digest: &Digest, meta: Meta) -> Result<Vec<u8>, StoreError> {
    let bound = Bound {
        name: name.to_string(),
        digest: digest.clone(),
        meta,
        when: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|since| since.as_secs())
            .unwrap_or(0),
    };
    serde_json::to_vec_pretty(&bound)
        .map_err(|e| StoreError::Corrupt(format!("that record cannot be written: {e}")))
}

/// The other direction.
pub(crate) fn read_record(bytes: &[u8]) -> Result<Bound, StoreError> {
    serde_json::from_slice(bytes)
        .map_err(|e| StoreError::Corrupt(format!("that record cannot be read: {e}")))
}

/// Why something could not be kept, or found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreError {
    /// The system said no: no permission, no space, no such directory.
    Io(String),
    /// Something is there and is not what it should be.
    Corrupt(String),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(why) => write!(f, "the store could not be reached: {why}"),
            Self::Corrupt(why) => write!(f, "what the store has is not what it should be: {why}"),
        }
    }
}

impl std::error::Error for StoreError {}
