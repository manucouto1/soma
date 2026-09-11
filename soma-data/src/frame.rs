//! A batch of columns, which is what a source answers with.

use arrow_array::RecordBatch;
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::SchemaRef;
use arrow_select::concat::concat_batches;
use somatize_core::Value;
use std::fmt;

/// Rows and columns, with what each is called and holds. A type of ours, because a
/// codec needs one local — and because **the conversion to a tensor is a node**.
#[derive(Debug, Clone)]
pub struct Frame(RecordBatch);

impl Frame {
    /// What gets written beside the bytes. Named after the format: whoever reads it
    /// may be a `polars` on the other side of the wall.
    pub const KIND: &'static str = "arrow.RecordBatch";

    /// This batch, as a frame.
    pub fn new(batch: RecordBatch) -> Self {
        Self(batch)
    }

    /// How many rows it brings, which says whether a span was short.
    pub fn rows(&self) -> usize {
        self.0.num_rows()
    }

    /// What the columns are called and hold, without reading a value.
    pub fn schema(&self) -> &SchemaRef {
        self.0.schema_ref()
    }

    /// The batch itself, for whoever brought their own engine.
    pub fn batch(&self) -> &RecordBatch {
        &self.0
    }

    /// As a value crossing an edge. `Opaque`: the core will not learn what a column is.
    pub fn value(self) -> Value {
        Value::opaque(self)
    }

    /// The frame this value carries, if it carries one.
    pub fn of(value: &Value) -> Option<&Self> {
        value.downcast::<Self>()
    }

    /// What it weighs: Arrow IPC, buffers and all, with no per-value work.
    pub fn written(&self) -> Result<Vec<u8>, FrameError> {
        let mut out = Vec::new();
        let mut writer = StreamWriter::try_new(&mut out, self.schema())
            .map_err(|e| FrameError(format!("a frame could not be written down: {e}")))?;
        writer
            .write(&self.0)
            .map_err(|e| FrameError(format!("a frame could not be written down: {e}")))?;
        writer
            .finish()
            .map_err(|e| FrameError(format!("a frame could not be written down: {e}")))?;
        drop(writer);
        Ok(out)
    }

    /// And back — one frame, however many batches the stream holds.
    pub fn read(bytes: &[u8]) -> Result<Self, FrameError> {
        let reader = StreamReader::try_new(bytes, None)
            .map_err(|e| FrameError(format!("those bytes are not a frame: {e}")))?;
        let schema = reader.schema();
        let batches: Vec<RecordBatch> = reader
            .collect::<Result<_, _>>()
            .map_err(|e| FrameError(format!("those bytes are not a frame: {e}")))?;
        let whole = concat_batches(&schema, batches.iter())
            .map_err(|e| FrameError(format!("those rows would not join up: {e}")))?;
        Ok(Self(whole))
    }
}

/// Why that could not be written down, or read back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameError(String);

impl FrameError {
    /// The message.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FrameError {}
