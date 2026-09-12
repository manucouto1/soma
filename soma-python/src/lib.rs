//! The seam with Python: it translates, it does not decide. What it adds is the
//! id → Python object map and the two calling conventions. A domain rule written
//! here is in the wrong place.
//!
//! One folder per thing `somatize` exposes, the same words the core uses for the
//! same thing, and this file holds no type: what it says is **what is registered**,
//! which is the one list that has to be complete.

mod codec;
mod data;
mod errors;
mod graph;
mod health;
mod naming;
mod reasoning;
mod record;
#[cfg(feature = "remote")]
mod remote;
mod store;
mod study;

use pyo3::prelude::*;

#[pymodule]
fn _somatize(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<graph::PyGraph>()?;
    m.add_class::<graph::PyCtx>()?;
    m.add_class::<graph::PyOpaque>()?;
    #[cfg(feature = "remote")]
    m.add_class::<remote::PyBroker>()?;
    m.add_class::<store::PyStore>()?;
    m.add_class::<data::PyFrame>()?;
    m.add_class::<data::PySource>()?;
    m.add_class::<store::PyBound>()?;
    m.add_class::<record::PyRecorder>()?;
    m.add_class::<health::PyThresholds>()?;
    m.add_class::<study::PyPartition>()?;
    m.add_class::<study::PyPruner>()?;
    m.add_class::<study::PySampler>()?;
    m.add_class::<study::PySpace>()?;
    m.add_class::<study::PyPoint>()?;
    m.add_function(wrap_pyfunction!(health::verdict, m)?)?;
    m.add_function(wrap_pyfunction!(health::leaning, m)?)?;
    m.add_function(wrap_pyfunction!(health::about, m)?)?;
    m.add_function(wrap_pyfunction!(health::family, m)?)?;
    m.add_function(wrap_pyfunction!(reasoning::reasoning, m)?)?;
    m.add_function(wrap_pyfunction!(reasoning::reasoning_covers, m)?)?;
    m.add_function(wrap_pyfunction!(codec::codec, m)?)?;
    m.add_function(wrap_pyfunction!(codec::codecs_registered, m)?)?;
    #[cfg(feature = "remote")]
    {
        m.add_function(wrap_pyfunction!(remote::serve, m)?)?;
        m.add_function(wrap_pyfunction!(remote::serve_provisioned, m)?)?;
        m.add_function(wrap_pyfunction!(remote::listen, m)?)?;
        m.add_function(wrap_pyfunction!(remote::listen_provisioned, m)?)?;
    }
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
