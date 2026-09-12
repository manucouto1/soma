//! The seam with the rendezvous: where a host is, from Python. No domain decisions.
//!
//! Deciding what to pack is Python's, but not *who shares a catalog*: `wire_token`
//! answers opaque bytes equal exactly when two hosts are one wire, so Python groups
//! by equality without learning what a path is.

use crate::codec::Codecs;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use somatize_fabric_broker::{Embedded, Endpoint, Host, Path, Reaching, Session};
use somatize_fabric_wire::Artifact;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Where the hosts of a graph are, and how to reach them.
#[pyclass(name = "Broker", module = "somatize._somatize", frozen, subclass, dict)]
pub struct PyBroker {
    session: Arc<Session>,
    /// One handle per host, kept: two would stage the catalog on the unused one.
    handles: Mutex<BTreeMap<Host, Arc<Reaching>>>,
    /// Only for the `repr`.
    listed: Vec<String>,
}

#[pymethods]
impl PyBroker {
    /// A broker in this process. The values are `"host:port"` for a standing worker or
    /// an `argv` for one to start. Nothing is connected to here.
    #[new]
    #[pyo3(signature = (listing))]
    fn new(listing: &Bound<'_, PyDict>) -> PyResult<Self> {
        let mut listed = Vec::new();
        let mut hosts: Vec<(Host, Path)> = Vec::new();
        for (host, target) in listing.iter() {
            let host = Host::new(host.extract::<String>()?);
            let endpoint = endpoint_of(&host, &target)?;
            listed.push(format!("{host}={endpoint}"));
            hosts.push((host, Path::Direct { endpoint }));
        }
        listed.sort();
        Ok(Self {
            session: Arc::new(
                Session::with(Arc::new(Embedded::open(hosts))).packing(Arc::new(Codecs)),
            ),
            handles: Mutex::new(BTreeMap::new()),
            listed,
        })
    }

    /// Bytes equal for two hosts that share a wire. Asking is eager, connecting is not.
    fn wire_token<'py>(&self, py: Python<'py>, host: &str) -> PyResult<Bound<'py, PyBytes>> {
        let token = self
            .session
            .wire_token(&Host::new(host))
            .map_err(|why| PyRuntimeError::new_err(why.message().to_string()))?;
        Ok(PyBytes::new(py, &token))
    }

    /// Tells the host's wire what to provision the far side with, before the
    /// first job. Staged: nothing is sent until somebody dispatches, and even
    /// then only if the far side asks for it.
    fn provision(
        &self,
        host: &str,
        kind: String,
        id: String,
        blob: &[u8],
        runtime: &str,
    ) -> PyResult<()> {
        // Borrowed and copied once: as a `Vec<u8>`, PyO3 reads it a byte at a time —
        // 10 MB/s measured, 400 ms on a 4 MB artifact.
        self.reaching(&Host::new(host))
            .offering(Artifact::new(kind, id, blob.to_vec()), runtime)
            .map_err(|why| PyValueError::new_err(why.message().to_string()))
    }

    fn __repr__(&self) -> String {
        format!("Broker(embedded: {})", self.listed.join(", "))
    }
}

impl PyBroker {
    /// The handle for this host, made once and kept.
    pub fn reaching(&self, host: &Host) -> Arc<Reaching> {
        let mut handles = match self.handles.lock() {
            Ok(handles) => handles,
            Err(poisoned) => poisoned.into_inner(),
        };
        Arc::clone(
            handles.entry(host.clone()).or_insert_with(|| {
                Arc::new(Reaching::new(Arc::clone(&self.session), host.clone()))
            }),
        )
    }
}

/// A `"host:port"` or an `argv`, the same two shapes a `Worker` was opened with.
fn endpoint_of(host: &Host, target: &Bound<'_, PyAny>) -> PyResult<Endpoint> {
    if let Ok(addr) = target.extract::<String>() {
        return Ok(Endpoint::Address(addr));
    }
    match target.extract::<Vec<String>>() {
        Ok(argv) if !argv.is_empty() => Ok(Endpoint::Command(argv)),
        Ok(_) => Err(PyValueError::new_err(format!(
            "`{host}` is listed as a command with no program in it"
        ))),
        Err(_) => Err(PyValueError::new_err(format!(
            "a broker lists a host as a `\"host:port\"` address or as an `argv` list; \
             for `{host}` a `{}` arrived",
            target.get_type().name()?
        ))),
    }
}
