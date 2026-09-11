//! The codec for frames: Arrow IPC, in both directions.

use crate::Frame;
use somatize_core::Value;
use somatize_core::{Codec, CodecError, as_written, written_down};

/// Writes frames down and reads them back: the second implementor of `Codec`, from
/// another crate, which is what keeps the hole a hole.
pub struct Ipc;

impl Codec for Ipc {
    fn packed(&self, value: &Value) -> Result<Value, CodecError> {
        Ok(match value {
            Value::Opaque(_) => {
                let frame = Frame::of(value).ok_or_else(|| {
                    CodecError::new(
                        "this opaque value is not a frame, and Arrow IPC is all this codec \
                         knows how to write down",
                    )
                })?;
                written_down(
                    Frame::KIND,
                    frame.written().map_err(|e| CodecError::new(e.message()))?,
                )
            }
            Value::Map(pairs) => Value::map(
                pairs
                    .iter()
                    .map(|(key, value)| Ok((key.clone(), self.packed(value)?)))
                    .collect::<Result<Vec<_>, CodecError>>()?,
            ),
            Value::List(items) => Value::list(
                items
                    .iter()
                    .map(|item| self.packed(item))
                    .collect::<Result<Vec<_>, CodecError>>()?,
            ),
            other => other.clone(),
        })
    }

    fn unpacked(&self, value: &Value) -> Result<Value, CodecError> {
        if let Some((kind, bytes)) = as_written(value) {
            // Somebody else's kind is left as it arrived: the process that knows it may be
            // one hop further on.
            if kind != Frame::KIND {
                return Ok(value.clone());
            }
            return Ok(Frame::read(bytes)
                .map_err(|e| CodecError::new(e.message()))?
                .value());
        }
        Ok(match value {
            Value::Map(pairs) => Value::map(
                pairs
                    .iter()
                    .map(|(key, value)| Ok((key.clone(), self.unpacked(value)?)))
                    .collect::<Result<Vec<_>, CodecError>>()?,
            ),
            Value::List(items) => Value::list(
                items
                    .iter()
                    .map(|item| self.unpacked(item))
                    .collect::<Result<Vec<_>, CodecError>>()?,
            ),
            other => other.clone(),
        })
    }
}
