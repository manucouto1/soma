//! Who writes down what only exists in one process, so it can be kept or sent.
//!
//! It moves the frontier from *the opaque variant* to *the variant nobody
//! registered a codec for*. Packing happens before a message is built, so the
//! wire's own refusal still guards; and unlike a cache, a codec that fails does
//! stop the run.

use crate::{NodeId, Value};
use std::fmt;
use std::sync::Arc;

/// The reserved key that says a map is not a map. Here, so two codecs agree.
const PACKED: &str = "__soma_opaque__";

/// Where the bytes are, next to it.
const BYTES: &str = "bytes";

/// Something written down. `kind` names the type or format — `torch.Tensor` —
/// since it is how the far end knows who reads it back.
pub fn written_down(kind: impl Into<String>, bytes: Vec<u8>) -> Value {
    Value::map(vec![
        (PACKED.to_string(), Value::text(kind.into())),
        (BYTES.to_string(), Value::Bytes(Arc::new(bytes))),
    ])
}

/// What was written down in there, if that is what it is.
pub fn as_written(value: &Value) -> Option<(&str, &[u8])> {
    let Value::Map(pairs) = value else {
        return None;
    };
    let kind = pairs.iter().find(|(key, _)| key == PACKED)?;
    let bytes = pairs.iter().find(|(key, _)| key == BYTES)?;
    match (&kind.1, &bytes.1) {
        (Value::Text(kind), Value::Bytes(bytes)) => Some((kind, bytes)),
        _ => None,
    }
}

/// Whether anything in there was written down, at any depth.
pub fn anything_written(value: &Value) -> bool {
    if as_written(value).is_some() {
        return true;
    }
    match value {
        Value::Map(pairs) => pairs.iter().any(|(_, value)| anything_written(value)),
        Value::List(items) => items.iter().any(anything_written),
        _ => false,
    }
}

/// Writes down what cannot leave a process, and reads it back.
pub trait Codec: Send + Sync {
    /// This in a shape that can leave the process. Anything plain comes back as it was.
    fn packed(&self, value: &Value) -> Result<Value, CodecError>;

    /// And the live one back, on the side that will use it.
    fn unpacked(&self, value: &Value) -> Result<Value, CodecError>;
}

/// Every one of these packed, or the first that cannot be.
pub fn packed_all(
    codec: &dyn Codec,
    values: &[(NodeId, Value)],
) -> Result<Vec<(NodeId, Value)>, CodecError> {
    values
        .iter()
        .map(|(id, value)| Ok((id.clone(), codec.packed(value)?)))
        .collect()
}

/// And every one of these unpacked.
pub fn unpacked_all(
    codec: &dyn Codec,
    values: &[(NodeId, Value)],
) -> Result<Vec<(NodeId, Value)>, CodecError> {
    values
        .iter()
        .map(|(id, value)| Ok((id.clone(), codec.unpacked(value)?)))
        .collect()
}

/// Why something could not be written down, or read back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecError(String);

impl CodecError {
    /// A failure described by a message.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// The message.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CodecError {}
