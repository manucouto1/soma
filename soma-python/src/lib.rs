//! The seam with Python: it translates, it does not decide. What it adds is the
//! id → Python object map and the two calling conventions. A domain rule written
//! here is in the wrong place.

#[cfg(feature = "remote")]
mod broker;
mod codec;
mod frame;
mod health;
mod node;
mod reasoning;
#[cfg(feature = "remote")]
mod remote;
mod source;
mod store;
mod study;
mod value;
mod watcher;

use codec::Codecs;
use node::{PyCtx, PyNode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
// Not behind `remote`: these are the core's, and gating them broke
// `--no-default-features`, which is what that build exists to prove.
use somatize_core::{
    CacheError, Checked, CompileError, Device, DeviceError, Executor, Graph, GraphError, Host,
    Keys, NodeEntry, NodeId, Packing, Plan, Recipe, RunError,
};
use somatize_store::Cache;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

/// Translates the core's error into the exception a Python user expects.
fn to_py_err(e: GraphError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The same for a name that names no place to execute.
fn device_err(e: DeviceError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The same for a failure while deciding the shape of the execution.
fn compile_err(e: CompileError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A cache declared where it cannot be honoured, raised before the first node runs.
fn memory_err(e: CacheError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The same for a run failure.
fn run_err(e: RunError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// What was handed to `stamping=`. Text on both sides, never `str()`: a `Path`
/// that stringifies into a home directory means nothing on the reading machine.
fn stamped(said: &Bound<'_, PyAny>) -> PyResult<Vec<(String, String)>> {
    let map = said.downcast::<PyDict>().map_err(|_| {
        PyValueError::new_err(format!(
            "`stamping` takes a dict of text to text; a `{}` arrived",
            said.get_type()
                .name()
                .map_or_else(|_| "?".to_string(), |name| name.to_string())
        ))
    })?;
    map.iter()
        .map(
            |(what, told)| match (what.extract::<String>(), told.extract::<String>()) {
                (Ok(what), Ok(told)) => match somatize_core::OURS.contains(&what.as_str()) {
                    // Refused, not dropped: a value claiming another node produced it is the mistake
                    // this exists to make impossible.
                    true => Err(PyValueError::new_err(format!(
                        "`{what}` is written by the engine itself, so `stamping` cannot set it: \
                     {} are its own. Anything else is yours",
                        somatize_core::OURS.join(", "),
                    ))),
                    false => Ok((what, told)),
                },
                _ => Err(PyValueError::new_err(format!(
                    "`stamping` takes text on both sides, and `{what}` is stamped with `{told}`"
                ))),
            },
        )
        .collect()
}

/// `somatize.Graph` — the core's topology plus the implementations.
#[pyclass(name = "Graph", module = "somatize._somatize", subclass)]
struct PyGraph {
    /// What exists, where each runs, what is remembered, and what executes it. Checked
    /// always: this builds by call, and every call answers its own mistake.
    graph: Graph<Checked>,
    /// The object as the user passed it, so it can be handed back.
    implementations: HashMap<String, PyObject>,
    /// How it is walked, once it has been asked. Emptied by [`writing`](PyGraph::writing).
    plan: Mutex<Option<Arc<Plan>>>,
}

#[pymethods]
impl PyGraph {
    #[new]
    fn new() -> Self {
        Self {
            graph: Graph::default(),
            implementations: HashMap::new(),
            plan: Mutex::new(None),
        }
    }

    /// Adds a node and returns its id. `node(obj)` names it for you, `node("id", obj)`
    /// you name it.
    #[pyo3(signature = (*args))]
    fn node(&mut self, args: &Bound<'_, PyTuple>) -> PyResult<String> {
        let (id, implementation) = self.name_and_object(args)?;

        // Before touching the graph: an object that cannot be a node fails here.
        let wrapped = PyNode::new(&implementation)?;

        // Said here, where the object is: the class's name is half of a key.
        let identity = type_name(&implementation)?;
        self.writing()
            .add(id.clone(), Arc::new(wrapped), identity)
            .map_err(to_py_err)?;
        self.implementations
            .insert(id.to_string(), implementation.unbind());
        Ok(id.to_string())
    }

    /// Connects two nodes. Both have to exist already.
    fn edge(&mut self, source: &str, target: &str) -> PyResult<()> {
        self.writing().add_edge(source, target).map_err(to_py_err)?;
        Ok(())
    }

    /// Places a node on a device: the primitive `.on()` ends at.
    fn place(&mut self, node_id: &str, device: &str) -> PyResult<()> {
        let id = self.known(node_id)?;
        let device: Device = device.parse().map_err(device_err)?;
        self.said(&id, |e| e.device = Some(device));
        Ok(())
    }

    /// Sends a node to a host by name; what it resolves to is `forward(broker=…)`'s.
    fn place_at(&mut self, node_id: &str, host: &str) -> PyResult<()> {
        let id = self.known(node_id)?;
        self.said(&id, |e| e.host = Some(Host::from(host)));
        Ok(())
    }

    /// Says its state does not change from here, with a digest if the caller can hash.
    /// It **declares**: making it true is `somatize.torch.freeze`.
    #[pyo3(signature = (node_id, state = None))]
    fn freeze(&mut self, node_id: &str, state: Option<String>) -> PyResult<()> {
        let id = self.known(node_id)?;
        self.said(&id, |e| e.frozen = Some(somatize_core::Frozen { state }));
        Ok(())
    }

    /// Says it maps over its input's items, which buys a cache with the grain of one.
    fn mapped(&mut self, node_id: &str) -> PyResult<()> {
        let id = self.known(node_id)?;
        self.said(&id, |e| e.mapped = true);
        Ok(())
    }

    /// Says its output is worth keeping, with a salt to tell apart two runs.
    #[pyo3(signature = (node_id, salt = None))]
    fn cache(&mut self, node_id: &str, salt: Option<String>) -> PyResult<()> {
        let id = self.known(node_id)?;
        self.said(&id, |e| e.cached = Some(somatize_core::Cached { salt }));
        Ok(())
    }

    /// What it was built with, digested. In the key: `Embed(512)` and `Embed(64)` are
    /// one class and two answers.
    fn declared_as(&mut self, node_id: &str, declaration: &str) -> PyResult<()> {
        let id = self.known(node_id)?;
        self.said(&id, |e| e.declaration = Some(declaration.to_string()));
        Ok(())
    }

    /// Which version of the code it was written against. Never in a key.
    fn written_as(&mut self, node_id: &str, fingerprint: &str) -> PyResult<()> {
        let id = self.known(node_id)?;
        self.said(&id, |e| e.fingerprint = Some(fingerprint.to_string()));
        Ok(())
    }

    /// Which nodes are settled, and at what state — `None` for one with none.
    fn frozen<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.about(py, |e| e.frozen.as_ref().map(|f| f.state.clone()))
    }

    /// Which nodes are kept, and under what salt.
    fn cached<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.about(py, |e| e.cached.as_ref().map(|c| c.salt.clone()))
    }

    /// What implements each node, by name.
    fn identities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.about(py, |e| e.identity.clone().map(Some))
    }

    /// What each node was built with, where it could be said.
    fn declarations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.about(py, |e| e.declaration.clone().map(Some))
    }

    /// Which version of the code each node was written against, where noted.
    fn fingerprints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.about(py, |e| e.fingerprint.clone().map(Some))
    }

    /// Which nodes map over their input's items. `mapped_nodes`, since `mapped` is
    /// already the setter.
    fn mapped_nodes(&self) -> Vec<String> {
        self.graph
            .entries()
            .filter(|e| e.mapped)
            .map(|e| e.id().to_string())
            .collect()
    }

    /// Which host each node sent away runs on, in declaration order.
    fn hosts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for entry in self.graph.entries() {
            if let Some(host) = &entry.host {
                out.set_item(entry.id().to_string(), host.to_string())?;
            }
        }
        Ok(out)
    }

    /// Where each placed node runs, in declaration order.
    fn devices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for entry in self.graph.entries() {
            if let Some(device) = &entry.device {
                out.set_item(entry.id().to_string(), device.to_string())?;
            }
        }
        Ok(out)
    }

    /// The ids, in insertion order.
    fn nodes(&self) -> Vec<String> {
        self.graph.nodes().map(NodeId::to_string).collect()
    }

    /// The edges as `(source, target)` pairs, by source in node order.
    fn edges(&self) -> Vec<(String, String)> {
        self.graph
            .edges()
            .map(|e| (e.source.to_string(), e.target.to_string()))
            .collect()
    }

    /// The nodes where execution enters.
    fn roots(&self) -> Vec<String> {
        self.graph.roots().map(NodeId::to_string).collect()
    }

    /// The nodes where it leaves.
    fn leaves(&self) -> Vec<String> {
        self.graph.leaves().map(NodeId::to_string).collect()
    }

    /// The nodes feeding into `node_id`.
    fn predecessors(&self, node_id: &str) -> PyResult<Vec<String>> {
        let id = self.known(node_id)?;
        Ok(self
            .graph
            .predecessors(&id)
            .map(NodeId::to_string)
            .collect())
    }

    /// The nodes `node_id` feeds into.
    fn successors(&self, node_id: &str) -> PyResult<Vec<String>> {
        let id = self.known(node_id)?;
        Ok(self.graph.successors(&id).map(NodeId::to_string).collect())
    }

    /// The nodes in an order where each comes after its predecessors.
    fn topological_sort(&self) -> Vec<String> {
        self.graph
            .topological_sort()
            .into_iter()
            .map(NodeId::to_string)
            .collect()
    }

    /// The object you registered under `node_id`, or `None`.
    fn implementation(&self, node_id: &str) -> Option<&PyObject> {
        self.implementations.get(node_id)
    }

    /// How this graph will be walked: the decided shape, already distributed.
    fn plan(&self) -> PyResult<String> {
        Ok(format!("{:?}", self.planned()?))
    }

    /// The same shape as data, for whoever draws it: parsing a `Debug` is how a
    /// renderer starts lying.
    fn plan_json(&self) -> PyResult<String> {
        serde_json::to_string(&*self.planned()?).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// What each node's output will be called, with nothing executed. A `.mapped()` node
    /// is absent, which means *cannot tell* and never *did not change*.
    #[pyo3(signature = (input = None, *, store = None))]
    fn foreseen_json(
        &self,
        input: Option<&Bound<'_, PyAny>>,
        store: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<String> {
        let start = match input {
            Some(obj) => value::from_py(obj)?,
            None => somatize_core::Value::Null,
        };
        let plan = self.planned()?;

        let kept = store::opened(store)?;
        let cache = kept.as_ref().map(|kept| Cache::over(&**kept));
        let packing = cache.as_ref().map(|cache| Packing::over(cache, &Codecs));
        // No engine: asking what things will be called runs nothing, and without
        // a keeper there is no algorithm to hash with, so nothing has a name.
        let (named, unneeded) = match &packing {
            Some(packing) => Recipe::over(&self.graph, packing).foreseen(&plan, &start),
            None => Default::default(),
        };
        let named: BTreeMap<&NodeId, &Keys> = named.iter().collect();
        let unneeded: BTreeSet<&NodeId> = unneeded.iter().collect();
        serde_json::to_string(&serde_json::json!({
            "keys": named,
            "unneeded": unneeded,
        }))
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Executes the whole graph. `broker=` says where each host is, `store=` is where
    /// `.cached()` looks, `watching=` is told as it happens, `stamping=` is written down.
    #[pyo3(signature = (input = None, *, broker = None, store = None, watching = None, stamping = None))]
    fn forward(
        &self,
        py: Python<'_>,
        input: Option<&Bound<'_, PyAny>>,
        broker: Option<&Bound<'_, PyAny>>,
        store: Option<&Bound<'_, PyAny>>,
        watching: Option<&Bound<'_, PyAny>>,
        stamping: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let start = match input {
            Some(obj) => value::from_py(obj)?,
            None => somatize_core::Value::Null,
        };
        let plan = self.planned()?;

        // The broker's own handle: a second one would carry a catalog nobody dispatches.
        #[cfg(feature = "remote")]
        let met: Vec<(Host, std::sync::Arc<somatize_fabric_broker::Reaching>)> = match broker {
            None => Vec::new(),
            Some(obj) => {
                let broker = obj.downcast::<broker::PyBroker>().map_err(|_| {
                    PyValueError::new_err(format!(
                        "`broker` takes a Broker; a `{}` arrived",
                        obj.get_type()
                            .name()
                            .map_or_else(|_| "?".to_string(), |name| name.to_string())
                    ))
                })?;
                self.graph
                    .hosts()
                    .into_iter()
                    .map(|host| (host.clone(), broker.get().reaching(host)))
                    .collect()
            }
        };

        // Better than running it here and quietly ignoring `.at()`.
        #[cfg(not(feature = "remote"))]
        if broker.is_some() {
            return Err(PyValueError::new_err(
                "this build has no transport in it, so `broker` cannot be honoured: \
                 install the remote half, or run the graph without placing anything",
            ));
        }

        // Whether or not there is a store: a wrong `.cached()` is wrong today.
        if self.keeps_anything() {
            self.graph.cacheable().map_err(memory_err)?;
        }
        let kept = store::opened(store)?;
        let cache = kept.as_ref().map(|kept| Cache::over(&**kept));
        // Codecs in front, so the store never learns Python exists.
        let packing = cache.as_ref().map(|cache| Packing::over(cache, &Codecs));

        // In with or without a keeper: a worker may be the only one keeping anything.
        let mut executor = Executor::new(&self.graph);
        #[cfg(feature = "remote")]
        for (host, reaching) in &met {
            executor = executor.reaching(host.clone(), reaching.as_ref());
        }
        if let Some(packing) = &packing {
            executor = executor.keeping(packing);
        }
        // Sorted: provenance that depends on how a dict was built cannot be compared.
        if let Some(stamping) = stamping {
            let mut said = stamped(stamping)?;
            said.sort();
            executor = executor.stamping(said);
        }
        // Before the GIL is released: what it holds cannot be reached for without it.
        let told = watching.map(watcher::watching).transpose()?;
        if let Some(told) = &told {
            executor = executor.watching(told.as_ref());
        }
        // Mandatory: a wave's threads would all hang waiting for the GIL.
        let out = py
            .allow_threads(|| executor.run(&plan, start))
            .map_err(run_err)?;
        value::to_py(py, &out)
    }

    fn __len__(&self) -> usize {
        self.graph.len()
    }

    fn __contains__(&self, node_id: &str) -> bool {
        self.graph.contains(&NodeId::from(node_id))
    }

    fn __repr__(&self) -> String {
        format!(
            "Graph({} nodes, {} edges)",
            self.graph.len(),
            self.graph.edges().count()
        )
    }
}

impl PyGraph {
    /// The graph, to write on. Every mutation goes through here, so a remembered
    /// plan cannot outlive the graph it was made of — the alternative is a list of
    /// which fields a plan reads, and that list is what goes stale in silence.
    fn writing(&mut self) -> &mut Graph<Checked> {
        *self.plan.get_mut().expect("nobody panics holding this") = None;
        &mut self.graph
    }

    /// How this graph is walked, placement and all: nobody here wants one without
    /// the other. Remembered, since a graph does not move between one `forward`
    /// and the next and compiling is most of what a cheap one spends.
    fn planned(&self) -> PyResult<Arc<Plan>> {
        let mut remembered = self.plan.lock().expect("nobody panics holding this");
        if let Some(plan) = remembered.as_ref() {
            return Ok(Arc::clone(plan));
        }
        // Only what worked: a graph nobody can walk has to say so every time.
        let plan = Arc::new(
            Plan::of(&self.graph)
                .map_err(compile_err)?
                .distributed(&self.graph),
        );
        *remembered = Some(Arc::clone(&plan));
        Ok(plan)
    }

    /// Reads `(obj)` or `(id, obj)`; without an id, `CleanText` → `clean_text`.
    fn name_and_object<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<(NodeId, Bound<'py, PyAny>)> {
        match args.len() {
            1 => {
                let obj = args.get_item(0)?;
                let wanted = snake_case(&type_name(&obj)?);
                Ok((self.graph.free_id(&wanted), obj))
            }
            2 => Ok((
                NodeId::from(args.get_item(0)?.extract::<String>()?),
                args.get_item(1)?,
            )),
            n => Err(PyValueError::new_err(format!(
                "takes (object) or (id, object), not {n} arguments"
            ))),
        }
    }

    /// What is said about each node, in declaration order. Written once for four.
    fn about<'py>(
        &self,
        py: Python<'py>,
        what: impl Fn(&NodeEntry) -> Option<Option<String>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for entry in self.graph.entries() {
            if let Some(said) = what(entry) {
                out.set_item(entry.id().to_string(), said)?;
            }
        }
        Ok(out)
    }

    /// Writes on a node `known` has just checked exists.
    fn said(&mut self, id: &NodeId, what: impl FnOnce(&mut NodeEntry)) {
        what(self.writing().entry_mut(id).expect("`known` checked it"));
    }

    /// Whether any node keeps its output, so a graph declaring nothing pays nothing.
    fn keeps_anything(&self) -> bool {
        self.graph.entries().any(|e| e.cached.is_some())
    }

    /// An id we know is in the graph, or the same error the core would give.
    fn known(&self, node_id: &str) -> PyResult<NodeId> {
        let id = NodeId::from(node_id);
        if self.graph.contains(&id) {
            Ok(id)
        } else {
            Err(to_py_err(GraphError::UnknownNode(id)))
        }
    }
}

/// The name of a Python object's class.
fn type_name(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    obj.get_type().name()?.extract()
}

/// `CleanText` → `clean_text`, only for default names.
fn snake_case(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for (i, c) in name.chars().enumerate() {
        if c.is_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.extend(c.to_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

#[pymodule]
fn _somatize(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGraph>()?;
    m.add_class::<PyCtx>()?;
    m.add_class::<value::PyOpaque>()?;
    #[cfg(feature = "remote")]
    m.add_class::<broker::PyBroker>()?;
    m.add_class::<store::PyStore>()?;
    m.add_class::<frame::PyFrame>()?;
    m.add_class::<source::PySource>()?;
    m.add_class::<store::PyBound>()?;
    m.add_class::<watcher::PyRecorder>()?;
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
