//! The core's errors, as the exceptions a Python user expects. One function each,
//! because a single `impl From` would need a type of our own to hang it on.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use somatize_core::{CacheError, CompileError, DeviceError, GraphError, RunError};

/// Translates the core's error into the exception a Python user expects.
pub fn to_py_err(e: GraphError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The same for a name that names no place to execute.
pub fn device_err(e: DeviceError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The same for a failure while deciding the shape of the execution.
pub fn compile_err(e: CompileError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A cache declared where it cannot be honoured, raised before the first node runs.
pub fn memory_err(e: CacheError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The same for a run failure.
pub fn run_err(e: RunError) -> PyErr {
    PyValueError::new_err(e.to_string())
}
