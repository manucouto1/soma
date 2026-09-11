//! Turning what only exists in this process into bytes, and back — so the frontier
//! moves from *the opaque variant* to *the one nobody registered a codec for*.
//!
//! ```python
//! codec("torch.Tensor", torch.Tensor, dump=..., load=...)
//! ```
//!
//! ```text
//! {"__soma_opaque__": "torch.Tensor", "bytes": b"..."}
//! ```
//!
//! What `load` gives back is a **leaf**: the graph that produced it is gone, which
//! is why a cached prefix has to be frozen.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::GILOnceCell;
use pyo3::types::{PyBytes, PyDict, PyTuple};
use somatize_core::Value;
use somatize_core::{Codec, CodecError, anything_written, as_written, written_down};
use somatize_data::{Frame, Ipc};

/// What is registered, `kind → (type, dump, load)`. Walked in registration order,
/// so a subclass registered after its base wins.
static CODECS: GILOnceCell<Py<PyDict>> = GILOnceCell::new();

fn codecs(py: Python<'_>) -> &Bound<'_, PyDict> {
    CODECS.get_or_init(py, || PyDict::new(py).unbind()).bind(py)
}

/// How objects of a type are written down and read back. The `kind` is what a store
/// keeps forever: name it after the type, not after the run.
#[pyfunction]
#[pyo3(signature = (kind, of_type, *, dump, load))]
pub fn codec(
    py: Python<'_>,
    kind: &str,
    of_type: PyObject,
    dump: PyObject,
    load: PyObject,
) -> PyResult<()> {
    let entry = PyTuple::new(py, [of_type, dump, load])?;
    codecs(py).set_item(kind, entry)
}

/// What has a codec registered today, in the order they were registered.
#[pyfunction]
pub fn codecs_registered(py: Python<'_>) -> Vec<String> {
    codecs(py)
        .keys()
        .iter()
        .filter_map(|kind| kind.extract::<String>().ok())
        .collect()
}

/// The same two passes for a wire. A unit struct: the registry is the process's.
pub struct Codecs;

impl Codec for Codecs {
    fn packed(&self, value: &Value) -> Result<Value, CodecError> {
        pack(value).map_err(CodecError::new)
    }

    fn unpacked(&self, value: &Value) -> Result<Value, CodecError> {
        unpack(value).map_err(CodecError::new)
    }
}

/// Every opaque in there, written down, without taking the GIL if there are none.
pub(crate) fn pack(value: &Value) -> Result<Value, String> {
    if value.travels() {
        return Ok(value.clone());
    }
    Python::with_gil(|py| written(py, value)).map_err(|e| e.to_string())
}

fn written(py: Python<'_>, value: &Value) -> PyResult<Value> {
    Ok(match value {
        // Not everything opaque came from Python: a frame weighs Arrow IPC, and a graph
        // carrying tensors **and** rows asks each codec in turn.
        Value::Opaque(_) if Frame::of(value).is_some() => Ipc
            .packed(value)
            .map_err(|e| PyValueError::new_err(e.to_string()))?,
        Value::Opaque(_) => {
            let obj = value.downcast::<PyObject>().ok_or_else(|| {
                PyValueError::new_err(
                    "this opaque value was not put there by Python and is not a frame, \
                     so there is nothing here that knows how to write it down",
                )
            })?;
            let obj = obj.bind(py);
            let (kind, dump) = codec_for(py, obj)?;
            let written = dump.call1((obj,))?;
            let bytes = written.downcast::<PyBytes>().map_err(|_| {
                PyValueError::new_err(format!(
                    "the codec for `{kind}` has to return bytes, and it returned a `{}`",
                    written
                        .get_type()
                        .name()
                        .map(|n| n.to_string())
                        .unwrap_or_default()
                ))
            })?;
            written_down(kind, bytes.as_bytes().to_vec())
        }
        Value::Map(pairs) => Value::map(
            pairs
                .iter()
                .map(|(key, value)| Ok((key.clone(), written(py, value)?)))
                .collect::<PyResult<Vec<_>>>()?,
        ),
        Value::List(items) => Value::list(
            items
                .iter()
                .map(|item| written(py, item))
                .collect::<PyResult<Vec<_>>>()?,
        ),
        other => other.clone(),
    })
}

/// The codec for this object: the first registered type it is an instance of.
fn codec_for<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<(String, Bound<'py, PyAny>)> {
    if let Some(found) = matching(py, obj)? {
        return Ok(found);
    }
    // The same second chance, the other way round: a kind is named after the type.
    for name in type_names(obj)? {
        summon(py, &name);
    }
    if let Some(found) = matching(py, obj)? {
        return Ok(found);
    }
    Err(PyValueError::new_err(format!(
        "a `{}` cannot leave this process: nothing says how to write one down. \
         Register it with `codec(\"a name\", {0}, dump=..., load=...)`, which is \
         what `somatize.torch` does for a tensor on being imported",
        obj.get_type().name()?
    )))
}

/// And the way back.
pub(crate) fn unpack(value: &Value) -> Result<Value, String> {
    if !anything_written(value) {
        return Ok(value.clone());
    }
    Python::with_gil(|py| read(py, value)).map_err(|e| e.to_string())
}

fn read(py: Python<'_>, value: &Value) -> PyResult<Value> {
    if let Some((kind, bytes)) = as_written(value) {
        // Before the registry: the format is ours, and a user would be overriding it.
        if kind == Frame::KIND {
            return Ipc
                .unpacked(value)
                .map_err(|e| PyValueError::new_err(e.to_string()));
        }
        let (_, load) = named(py, kind)?;
        let obj = load.call1((PyBytes::new(py, bytes),))?;
        return Ok(Value::opaque(obj.unbind()));
    }
    Ok(match value {
        Value::Map(pairs) => Value::map(
            pairs
                .iter()
                .map(|(key, value)| Ok((key.clone(), read(py, value)?)))
                .collect::<PyResult<Vec<_>>>()?,
        ),
        Value::List(items) => Value::list(
            items
                .iter()
                .map(|item| read(py, item))
                .collect::<PyResult<Vec<_>>>()?,
        ),
        other => other.clone(),
    })
}

/// The codec registered under that name.
fn named<'py>(py: Python<'py>, kind: &str) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let entry = match codecs(py).get_item(kind)? {
        Some(entry) => Some(entry),
        // Nothing registers it **yet**: a worker starts empty, and what wrote these bytes
        // may be a codec this process never imported.
        None => {
            summon(py, kind);
            codecs(py).get_item(kind)?
        }
    };
    let entry = entry.ok_or_else(|| {
        PyValueError::new_err(format!(
            "what is kept there was written by the codec for `{kind}`, and nothing \
             registers one now: importing whatever registered it is what is missing"
        ))
    })?;
    let entry = entry.downcast::<PyTuple>()?;
    Ok((entry.get_item(0)?, entry.get_item(2)?))
}

/// The first registered type this object is an instance of, if any is.
fn matching<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Option<(String, Bound<'py, PyAny>)>> {
    for (kind, entry) in codecs(py).iter() {
        let entry = entry.downcast::<PyTuple>()?;
        if obj.is_instance(&entry.get_item(0)?)? {
            return Ok(Some((kind.extract()?, entry.get_item(1)?)));
        }
    }
    Ok(None)
}

/// Its type and everything it inherits, so an `nn.Parameter` finds a tensor's codec.
fn type_names(obj: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let mut names = Vec::new();
    for class in obj.get_type().mro().iter() {
        let module = class
            .getattr("__module__")
            .and_then(|m| m.extract::<String>());
        let name = class
            .getattr("__qualname__")
            .and_then(|n| n.extract::<String>());
        if let (Ok(module), Ok(name)) = (module, name) {
            names.push(format!("{module}.{name}"));
        }
    }
    Ok(names)
}

/// Imports whoever registers this kind. Silent on failure: the caller's message
/// names what is missing and reads better.
fn summon(py: Python<'_>, kind: &str) {
    let _ = py
        .import("somatize._codecs")
        .and_then(|module| module.call_method1("summon", (kind,)));
}
