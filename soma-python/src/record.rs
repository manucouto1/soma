//! What happened, on its way to Python, so a notebook can draw a curve **while**
//! it is being drawn.
//!
//! A fact reaches Python as the `dict` it would be written down as, and goes back
//! the same way — which is how a loss enters the record without the core learning
//! what one is.

use crate::store::PyStore;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use somatize_core::{Fact, Watcher};
use somatize_store::Recorder;
use std::sync::Arc;

/// Writes down what happened, one record per `forward` — or per `every` of them.
///
/// ```python
/// r = Recorder(store)                 # or Recorder(store, run="tuesday")
/// g.forward(x, watching=r)
/// store.resolve(f"run/{r.run}/0")     # what that forward did
/// r = Recorder(store, run="long", every=100)   # one record per hundred forwards
/// ...; r.flush()                               # the tail, when the run is over
/// ```
#[pyclass(name = "Recorder", module = "somatize._somatize", frozen)]
pub struct PyRecorder {
    inner: Arc<Recorder>,
}

#[pymethods]
impl PyRecorder {
    /// A recorder over this store. `summarising` names the kinds that go into the
    /// record itself, so reading them costs one scan instead of a fetch per forward.
    /// `every` is how many forwards share a record: they wait in memory until the
    /// forward after them begins or `flush` is called, which turns four files a
    /// step into two per segment — the difference on a filesystem that commits
    /// every file. A crash loses at most that many::
    ///
    ///     Recorder(store, run="tuesday", summarising=["loss"], every=100)
    #[new]
    #[pyo3(signature = (store, *, run = None, summarising = None, every = 1))]
    fn new(
        store: &PyStore,
        run: Option<String>,
        summarising: Option<Vec<String>>,
        every: usize,
    ) -> PyResult<Self> {
        if every == 0 {
            return Err(PyValueError::new_err(
                "`every` is how many forwards share a record: one at least",
            ));
        }
        let store = store.shared();
        let recorder = match run {
            Some(run) => Recorder::named(store, run),
            None => Recorder::over(store),
        };
        let recorder = match summarising {
            Some(kinds) => recorder.summarising(kinds),
            None => recorder,
        };
        Ok(Self {
            inner: Arc::new(recorder.every(every)),
        })
    }

    /// Writes the forwards still held in memory, as the last segment. Nothing to do
    /// with `every=1`, and what is said afterwards still lands in the right forward.
    fn flush(&self) {
        self.inner.flush();
    }

    /// What this run is called, which is the first half of every name it writes.
    #[getter]
    fn run(&self) -> &str {
        self.inner.run()
    }

    /// One fact from another vocabulary, in the same `dict`: that is how level 2 meets
    /// level 1 — in the record, not in a shared type.
    fn __call__(&self, fact: &Bound<'_, PyDict>) -> PyResult<()> {
        let kind = match fact.get_item("fact")? {
            Some(kind) => kind.extract::<String>()?,
            None => {
                return Err(PyValueError::new_err(
                    "a fact says what it is: give it a `fact` key naming it",
                ));
            }
        };
        let mut fields = Vec::new();
        for (name, what) in fact.iter() {
            let name: String = name.extract()?;
            if name == "fact" {
                continue;
            }
            // Text to text: the vocabulary is the caller's, the writing is not.
            fields.push((name, what.str()?.extract::<String>()?));
        }
        self.inner.said(&kind, fields);
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!("Recorder({})", self.inner.run())
    }
}

/// The recorder as the engine sees it. A wrapper, since both types are foreign.
struct Recording(Arc<Recorder>);

impl Watcher for Recording {
    fn saw(&self, fact: &Fact) {
        self.0.saw(fact);
    }
}

/// Hands every fact to a Python callable, taking the GIL from a wave's thread —
/// which is why the call does nothing but build a `dict`.
struct Calling(Py<PyAny>);

impl Watcher for Calling {
    fn saw(&self, fact: &Fact) {
        Python::with_gil(|py| {
            if let Err(e) = self.0.call1(py, (as_dict(py, fact),)) {
                // A watcher cannot fail: stopping a run because a print raised would be the
                // observability breaking what it observes.
                e.print(py);
            }
        });
    }
}

/// Several of them, in the order they were given.
struct Several(Vec<Box<dyn Watcher>>);

impl Watcher for Several {
    fn saw(&self, fact: &Fact) {
        for one in &self.0 {
            one.saw(fact);
        }
    }
}

/// One fact as the `dict` Python sees, which is the record's own shape.
fn as_dict<'py>(py: Python<'py>, fact: &Fact) -> Bound<'py, PyDict> {
    let (kind, fields) = fact.flattened();
    let said = PyDict::new(py);
    let _ = said.set_item("fact", kind);
    for (name, what) in fields {
        let _ = said.set_item(name, what);
    }
    said
}

/// Whatever `watching=` was given: a recorder, a callable, or a list of either.
pub fn watching(given: &Bound<'_, PyAny>) -> PyResult<Box<dyn Watcher>> {
    if let Ok(recorder) = given.downcast::<PyRecorder>() {
        // The typed path: no GIL per fact, and there are nodes times steps of them.
        return Ok(Box::new(Recording(recorder.get().inner.clone())));
    }
    if given.is_instance_of::<PyList>() || given.is_instance_of::<PyTuple>() {
        let several = given
            .try_iter()?
            .map(|one| watching(&one?))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(Box::new(Several(several)));
    }
    if !given.is_callable() {
        return Err(PyValueError::new_err(
            "`watching` takes a Recorder, anything callable, or a list of them; \
             what arrived is none of those",
        ));
    }
    Ok(Box::new(Calling(given.clone().unbind())))
}
