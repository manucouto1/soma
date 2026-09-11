//! Which rows, and where from.

use somatize_core::Value;
use std::fmt;

/// The rows a source is asked for. A span is a **position**, which is what makes a
/// stream cacheable: rows 400..500 are the same rows tomorrow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    /// The first row, counting from zero.
    pub at: u64,
    /// How many, at most: the last span of a dataset is short, which is no error.
    pub take: u64,
}

impl Span {
    /// `take` rows starting at `at`.
    pub fn new(at: u64, take: u64) -> Self {
        Self { at, take }
    }

    /// The span this value is, if it is one. A `Map` and not a pair, so a record shows
    /// `{"at": 4096, "take": 64}` instead of an order to remember.
    pub fn of(value: &Value) -> Result<Self, SpanError> {
        let (Some(at), Some(take)) = (value.get("at"), value.get("take")) else {
            return Err(SpanError(format!(
                "a source is asked for rows, and what arrived was a {}. It takes \
                 `{{\"at\": <first row>, \"take\": <how many>}}`",
                value.type_name()
            )));
        };
        Ok(Self::new(whole(at, "at")?, whole(take, "take")?))
    }

    /// As a value, which is how it is handed to a graph.
    pub fn value(&self) -> Value {
        Value::map(vec![
            ("at".to_string(), Value::number(self.at as f64)),
            ("take".to_string(), Value::number(self.take as f64)),
        ])
    }
}

/// A number that is a count: whole, and not negative.
fn whole(value: &Value, field: &str) -> Result<u64, SpanError> {
    let Value::Number(x) = value else {
        return Err(SpanError(format!(
            "`{field}` is a number of rows, and this is a {}",
            value.type_name()
        )));
    };
    if *x < 0.0 || x.fract() != 0.0 {
        return Err(SpanError(format!(
            "`{field}` is a count of rows, and it is {x}"
        )));
    }
    Ok(*x as u64)
}

/// Why that was not a span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanError(String);

impl SpanError {
    /// The message.
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SpanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SpanError {}
