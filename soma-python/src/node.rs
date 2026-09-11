//! A Python object seen as a Rust `Node`: `forward(input, ctx)` returns the output,
//! the same as in Rust.
//!
//! `Ctx` is a `#[pyclass]` and not a dict: it is the core's concept crossing the
//! seam, handed by type rather than by agreeing on keys.

use crate::value::{PyOpaque, from_py, to_py};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use somatize_core::{Ctx, Device, Node, NodeError, Value};

/// What a node knows beyond its input.
#[pyclass(name = "Ctx", module = "somatize._somatize", frozen)]
pub struct PyCtx {
    /// Where it was said to run, written the way torch does so `.to()` takes it.
    #[pyo3(get)]
    device: Option<String>,
}

#[pymethods]
impl PyCtx {
    /// One by hand, for whoever calls a `forward` themselves — a test, a trace, or
    /// somebody who would otherwise invent an object with a `device` attribute.
    #[new]
    #[pyo3(signature = (device = None))]
    fn new(device: Option<String>) -> Self {
        Self { device }
    }

    fn __repr__(&self) -> String {
        match &self.device {
            Some(device) => format!("Ctx(device={device})"),
            None => "Ctx()".to_string(),
        }
    }
}

/// A Python object with `forward(input, ctx)`, from the Rust side.
pub struct PyNode {
    obj: PyObject,
}

impl PyNode {
    /// Wraps the object, checking that it knows what it has to know.
    pub fn new(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if !obj.hasattr("forward")? {
            return Err(PyTypeError::new_err(format!(
                "a `{}` cannot be a node: it is missing forward()",
                obj.get_type().name()?
            )));
        }
        Ok(Self {
            obj: obj.clone().unbind(),
        })
    }
}

// Never in a Rust expression; here because `Node` asks for it, which is what makes
// forgetting it impossible for whoever does write Rust.
somatize_core::somatize!(PyNode);

impl Node for PyNode {
    fn forward(&self, input: &Value, ctx: &Ctx<'_>) -> Result<Value, NodeError> {
        Python::with_gil(|py| {
            let prepare = || -> PyResult<(PyObject, Py<PyCtx>)> {
                Ok((
                    to_py(py, input)?,
                    Py::new(
                        py,
                        PyCtx {
                            device: ctx.device.map(Device::to_string),
                        },
                    )?,
                ))
            };
            let (py_input, py_ctx) = prepare().map_err(as_node_error)?;

            let answer = self
                .obj
                .call_method1(py, "forward", (py_input, py_ctx))
                .map_err(as_node_error)?;
            if let Some(device) = ctx.device {
                obeyed(answer.bind(py), device)?;
            }
            from_py(answer.bind(py)).map_err(as_node_error)
        })
    }
}

/// Checks a placed node returned where it was told to. The only defence against one
/// ignoring its `ctx.device` in silence.
fn obeyed(answer: &Bound<'_, PyAny>, device: &Device) -> Result<(), NodeError> {
    let py = answer.py();
    // An `Opaque` is not the value: it carries it inside.
    let value = match answer.downcast::<PyOpaque>() {
        Ok(opaque) => opaque.get().value.bind(py).clone(),
        Err(_) => answer.clone(),
    };

    let Ok(landed) = value.getattr("device") else {
        return Ok(());
    };
    let landed = landed.str().map_err(as_node_error)?.to_string();
    let declared = device.to_string();
    if landed != declared {
        return Err(NodeError::new(format!(
            "it declared `{declared}` but returned a value on `{landed}`; a device \
             is obeyed in the node: move the parameters and the input with \
             `.to(ctx.device)`"
        )));
    }
    Ok(())
}

/// Whatever Python raised, said as the node's failure.
fn as_node_error(e: impl std::fmt::Display) -> NodeError {
    NodeError::new(e.to_string())
}
