//! The far side: serving whatever arrives, over standard input or a port.
//!
//! One thread per conversation — serving one at a time deadlocked on a wave's
//! two connections — and `stdout` **is** the wire, so no `println!` in a worker.

use crate::Catalog;
use crate::frame;
use crate::machine::{self, Machine};
use crate::{Answer, Label, Provision, Provisioned, Request};
use somatize_core::{Codec, unpacked_all};
use somatize_core::{Executor, Fact, Keeper, Outcome, Watcher};
use somatize_store::{Store, StoreError};
use std::io::{self, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// A worker about to serve: what it executes with, and where it listens.
pub struct Serving<'a> {
    source: Source<'a>,
    store: Option<&'a dyn Store>,
    keeper: Option<&'a dyn Keeper>,
    codec: Option<&'a dyn Codec>,
    every: Option<Duration>,
}

impl<'a> Serving<'a> {
    /// A worker that brings its own catalog.
    pub fn own(catalog: &'a Catalog) -> Self {
        Self {
            source: Source::Own(catalog),
            store: None,
            every: None,
            keeper: None,
            codec: None,
        }
    }

    /// A worker that starts empty and is sent what to execute, read by this.
    pub fn provisioned(provision: &'a dyn Provision) -> Self {
        Self {
            source: Source::Sent(provision),
            store: None,
            every: None,
            keeper: None,
            codec: None,
        }
    }

    /// The same worker, with somewhere to keep the artifacts it is sent, so one
    /// it already has costs no bytes.
    pub fn store(mut self, store: &'a dyn Store) -> Self {
        self.store = Some(store);
        self
    }

    /// Writes a reading of this machine to the store this often, idle or not. To
    /// the store and not the wire: an idle connection is one nobody is reading.
    pub fn reporting(mut self, every: Duration) -> Self {
        self.every = Some(every);
        self
    }

    /// The same worker, able to keep what the slices it runs produce. Apart from
    /// [`store`](Serving::store), which keeps artifacts rather than values.
    pub fn keeping(mut self, keeper: &'a dyn Keeper) -> Self {
        self.keeper = Some(keeper);
        self
    }

    /// Able to write down what only exists in a process. Must be the client's own.
    pub fn packing(mut self, codec: &'a dyn Codec) -> Self {
        self.codec = Some(codec);
        self
    }

    /// Serves over standard input until the client closes. Fails only on the wire:
    /// what gets executed travels its own failure back as an answer.
    pub fn over_stdin(self) -> io::Result<()> {
        let every = self.every;
        let shared = Shared::of(self);
        let stop = AtomicBool::new(false);
        // The handle, not the guard: a `StdoutLock` is not `Send` and a wave watches
        // from several threads.
        std::thread::scope(|scope| {
            if let Some(every) = every {
                let (shared, stop) = (&shared, &stop);
                scope.spawn(move || reporting(shared, every, stop));
            }
            let said = attend(&shared, io::stdin().lock(), io::stdout());
            // A pipe ends when the client goes; the scope waits for the clock.
            stop.store(true, Ordering::Relaxed);
            said
        })
    }

    /// Stands on `addr` and serves whoever connects. It does not return.
    pub fn listen(self, addr: impl ToSocketAddrs) -> io::Result<()> {
        self.listen_at(addr, |_| {})
    }

    /// The same, saying which address it opened on, so port `0` can be asked for.
    pub fn listen_at(
        self,
        addr: impl ToSocketAddrs,
        opened: impl FnOnce(SocketAddr),
    ) -> io::Result<()> {
        let listener = TcpListener::bind(addr)?;
        opened(listener.local_addr()?);

        let every = self.every;
        let shared = Shared::of(self);
        let shared = &shared;
        let stop = AtomicBool::new(false);
        let stop = &stop;

        std::thread::scope(|scope| {
            if let Some(every) = every {
                scope.spawn(move || reporting(shared, every, stop));
            }
            let mut alive: Vec<std::thread::ScopedJoinHandle<'_, ()>> = Vec::new();
            for arrival in listener.incoming() {
                let socket = match arrival {
                    Ok(socket) => socket,
                    // An `accept` that fails is noted, and we keep listening.
                    Err(e) => {
                        eprintln!("could not accept a connection: {e}");
                        continue;
                    }
                };
                let _ = socket.set_nodelay(true);
                // Or a months-old worker accumulates one handle per client served.
                alive.retain(|thread| !thread.is_finished());
                alive.push(scope.spawn(move || {
                    let Ok(copy) = socket.try_clone() else {
                        return;
                    };
                    if let Err(e) = attend(shared, BufReader::new(copy), socket) {
                        eprintln!("a session was cut off: {e}");
                    }
                }));
            }
            // The listener only ends if it broke; the scope waits for the clock.
            stop.store(true, Ordering::Relaxed);
        });
        Ok(())
    }
}

/// What every session shares, so an arriving catalog serves the next client too.
struct Shared<'a> {
    source: Source<'a>,
    store: Option<&'a dyn Store>,
    keeper: Option<&'a dyn Keeper>,
    codec: Option<&'a dyn Codec>,
    loaded: Mutex<Loaded<'a>>,
    /// When this process came up — not this session, or it would time reconnections.
    since: Instant,
    served: AtomicU64,
}

impl<'a> Shared<'a> {
    fn of(serving: Serving<'a>) -> Self {
        let loaded = match &serving.source {
            Source::Own(catalog) => Loaded::Own(catalog),
            Source::Sent(_) => Loaded::Empty,
        };
        Self {
            source: serving.source,
            store: serving.store,
            keeper: serving.keeper,
            codec: serving.codec,
            loaded: Mutex::new(loaded),
            since: Instant::now(),
            served: AtomicU64::new(0),
        }
    }

    /// A reading of this machine right now.
    fn reading(&self) -> Machine {
        Machine::here(self.since.elapsed(), self.served.load(Ordering::Relaxed))
    }

    /// What is inside, even poisoned: it holds a catalog, not half an invariant.
    fn held(&self) -> MutexGuard<'_, Loaded<'a>> {
        match self.loaded.lock() {
            Ok(inside) => inside,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

/// What one conversation remembers, so a client that cuts out leaves nothing.
#[derive(Default)]
struct Session {
    /// What was asked for, since the `Provision` arrives without its name.
    awaiting: Option<(String, String)>,
    /// The artifact this client greeted with, checked against `loaded` on every job.
    mine: Option<String>,
}

/// Where this worker's catalog comes from.
enum Source<'a> {
    /// It brings it.
    Own(&'a Catalog),
    /// The client sends it, and this knows how to interpret it.
    Sent(&'a dyn Provision),
}

/// What this worker can execute right now.
enum Loaded<'a> {
    /// Nothing yet: nobody has greeted.
    Empty,
    /// The one it brought.
    Own(&'a Catalog),
    /// One that arrived, and which artifact it came from.
    Sent { id: String, catalog: Catalog },
}

impl Loaded<'_> {
    /// The catalog to execute with right now, if there is one.
    fn ready(&self) -> Option<Catalog> {
        match self {
            Self::Empty => None,
            Self::Own(catalog) => Some((*catalog).clone()),
            Self::Sent { catalog, .. } => Some(catalog.clone()),
        }
    }
}

/// Puts what it saw back down the same connection, attributing nothing. Behind a
/// `Mutex`: a wave emits from several threads and half a frame cannot resync.
struct Relaying<'a, W: Write + Send> {
    to: &'a Mutex<W>,
}

impl<W: Write + Send> Watcher for Relaying<'_, W> {
    fn saw(&self, fact: &Fact) {
        // A fact that cannot be written means the connection is gone anyway.
        let Ok(encoded) = Answer::Saw(fact.clone()).to_bytes() else {
            return;
        };
        if let Ok(mut out) = self.to.lock() {
            let _ = frame::send(&mut *out, &encoded);
        }
    }
}

/// Writes a reading to the store on a clock, under what the machine calls itself
/// since `w1` is the client's word. One name, rewritten, so reading is a scan.
fn reporting(shared: &Shared<'_>, every: Duration, stop: &AtomicBool) {
    let Some(store) = shared.store else {
        return;
    };
    while !stop.load(Ordering::Relaxed) {
        let reading = shared.reading();
        let said = reading.said();
        let (kind, mut meta) = said.flattened();
        meta.insert(0, ("fact".into(), kind.to_string()));
        // All of it in the record, so reading costs a scan and never a fetch.
        if let Ok(digest) = store.put(&[]) {
            // Nobody to tell, and a worker's job is the work.
            let _ = store.bind(&machine::filed(&reading.id), &digest, meta);
        }
        // Slept in slices so shutting down does not wait out the interval.
        let mut left = every;
        while left > Duration::ZERO && !stop.load(Ordering::Relaxed) {
            let nap = left.min(Duration::from_millis(100));
            std::thread::sleep(nap);
            left -= nap;
        }
    }
}

/// The loop, with both ends as arguments so it is testable without a process.
fn attend(shared: &Shared<'_>, mut input: impl Read, output: impl Write + Send) -> io::Result<()> {
    let mut session = Session::default();
    // Shared with the watcher, which writes down this socket meanwhile.
    let output = Mutex::new(output);

    while let Some(payload) = frame::recv(&mut input)? {
        let answer = match Request::from_bytes(&payload) {
            Err(e) => Answer::Refused(e.to_string()),
            Ok(request) => reply(shared, &mut session, request, &output),
        };
        let encoded = answer.to_bytes().unwrap_or_else(|e| {
            // Staying quiet would leave the other side waiting forever.
            Answer::Failed(e.to_string())
                .to_bytes()
                .expect("text can always be written")
        });
        let mut out = output
            .lock()
            .map_err(|_| io::Error::other("this connection was poisoned by an earlier panic"))?;
        frame::send(&mut *out, &encoded)?;
    }
    Ok(())
}

fn reply<W: Write + Send>(
    shared: &Shared<'_>,
    session: &mut Session,
    request: Request,
    output: &Mutex<W>,
) -> Answer {
    match request {
        Request::Hello { runtime, offering } => match (&shared.source, offering) {
            // A worker with its own catalog, and a client that brings nothing.
            (Source::Own(_), None) => Answer::Ready,
            (Source::Own(_), Some(label)) => Answer::Refused(format!(
                "this worker already brings its catalog and does not accept a `{}` artifact",
                label.kind
            )),
            (Source::Sent(_), None) => Answer::Refused(
                "this worker starts empty and the client brings nothing to provision it with"
                    .into(),
            ),
            (Source::Sent(provision), Some(label)) => {
                if let Err(e) = provision.accepts(&runtime, &label.kind) {
                    return Answer::Refused(e.to_string());
                }
                session.mine = Some(label.id.clone());
                // `have`/`want`: already open or in the store means no bytes cross.
                if matches!(&*shared.held(), Loaded::Sent { id, .. } if *id == label.id) {
                    return Answer::Ready;
                }
                match kept(shared.store, *provision, &label) {
                    Err(e) => Answer::Refused(e),
                    Ok(Some(provisioned)) => {
                        *shared.held() = Loaded::Sent {
                            id: label.id,
                            catalog: provisioned.catalog,
                        };
                        Answer::Ready
                    }
                    Ok(None) => {
                        session.awaiting = Some((label.kind, label.id));
                        Answer::Send
                    }
                }
            }
        },
        Request::Provision { bytes } => {
            let Source::Sent(provision) = &shared.source else {
                return Answer::Refused("this worker is not provisioned".into());
            };
            let Some((kind, id)) = session.awaiting.take() else {
                return Answer::Refused("an artifact arrived that nobody had asked for".into());
            };
            match provision.provide(&kind, &bytes) {
                Ok(provisioned) => {
                    // For the next worker; failing to keep it only costs a resend.
                    if let Some(Err(e)) = shared.store.map(|store| keep(store, &kind, &id, &bytes))
                    {
                        eprintln!("the artifact could not be kept: {e}");
                    }
                    *shared.held() = Loaded::Sent {
                        id,
                        catalog: provisioned.catalog,
                    };
                    Answer::Ready
                }
                Err(e) => Answer::Refused(e.to_string()),
            }
        }
        Request::Work {
            plan,
            input,
            known,
            keys,
            mut slice,
        } => {
            // Before the work: after it, the reading is of a machine that stopped.
            shared.served.fetch_add(1, Ordering::Relaxed);
            Relaying { to: output }.saw(&shared.reading().said());

            // Released before executing, or every client serializes against the run.
            let ready = {
                let loaded = shared.held();
                match (&session.mine, &*loaded) {
                    // One catalog per worker: provisioned since the greeting, this would
                    // silently run somebody else's implementations.
                    (Some(mine), Loaded::Sent { id, .. }) if mine != id => {
                        return Answer::Failed(format!(
                            "this worker was provisioned with `{id}` after you greeted \
                             with `{mine}`, and it holds one catalog: reconnect, and \
                             stand up a second worker if both are needed at once"
                        ));
                    }
                    _ => loaded.ready(),
                }
            };
            let Some(catalog) = ready else {
                return Answer::Failed(
                    "this worker has no catalog yet: work arrived before the greeting".into(),
                );
            };
            // A slice cannot bring what runs its nodes. Joined by id, here.
            let missing = catalog.implementing(&mut slice);
            if let Some(first) = missing.first() {
                // The core's word for the same condition: one failure, one vocabulary.
                return Answer::Failed(format!(
                    "node `{first}` has no registered implementation on this worker{}",
                    match missing.len() {
                        1 => String::new(),
                        n => format!(", and nor do {} other(s) of this slice", n - 1),
                    }
                ));
            }
            // Fed in with or without a keeper here: a third host needs it too.
            let relaying = Relaying { to: output };
            let mut executor = Executor::new(&slice)
                // Told what the engine at home is told; the socket is this file's secret.
                .watching(&relaying);
            if let Some(keeper) = shared.keeper {
                executor = executor.keeping(keeper);
            }
            // Before anything reads it, not where a node is handed it: a value that
            // only passes through is never handed to anybody.
            let (input, known) = match shared.codec {
                None => (input, known),
                Some(codec) => match (codec.unpacked(&input), unpacked_all(codec, &known)) {
                    (Ok(input), Ok(known)) => (input, known),
                    (Err(e), _) | (_, Err(e)) => return Answer::Failed(e.to_string()),
                },
            };
            // What arrived is fed in as if this run had produced it.
            match executor.resume(&plan, input, known, keys) {
                Ok(outcome) => answering(shared.codec, outcome),
                Err(e) => Answer::Failed(e.to_string()),
            }
        }
    }
}

/// The answer to a slice that ran, with whatever stays here left out. Packing
/// goes first, or a tensor with a codec is dropped as untravellable.
fn answering(codec: Option<&dyn Codec>, outcome: Outcome) -> Answer {
    let Some(codec) = codec else {
        return Answer::Done(outcome.travelling());
    };
    let last = match codec.packed(&outcome.last) {
        Ok(last) => last,
        Err(e) => return Answer::Failed(e.to_string()),
    };
    let produced = outcome
        .produced
        .into_iter()
        .map(|(id, value)| {
            let written = codec.packed(&value).unwrap_or(value);
            (id, written)
        })
        .collect();
    Answer::Done(
        Outcome {
            last,
            produced,
            keys: outcome.keys,
        }
        .travelling(),
    )
}

/// What the store has for this artifact. Unreachable is a miss; unopenable fails.
fn kept(
    store: Option<&dyn Store>,
    provision: &dyn Provision,
    label: &Label,
) -> Result<Option<Provisioned>, String> {
    let Some(store) = store else { return Ok(None) };
    let bytes = match store.resolve(&name_of(&label.kind, &label.id)) {
        Err(e) => {
            eprintln!("the store could not be asked: {e}");
            return Ok(None);
        }
        Ok(None) => return Ok(None),
        Ok(Some(bound)) => match store.get(&bound.digest) {
            Ok(Some(bytes)) => bytes,
            // The record is right and the blob is missing: the client's turn again.
            Ok(None) => return Ok(None),
            Err(e) => {
                eprintln!("the store could not be read: {e}");
                return Ok(None);
            }
        },
    };
    provision
        .provide(&label.kind, &bytes)
        .map(Some)
        .map_err(|e| e.to_string())
}

/// Keeps an artifact under the name it announced itself with.
fn keep(store: &dyn Store, kind: &str, id: &str, bytes: &[u8]) -> Result<(), StoreError> {
    let digest = store.put(bytes)?;
    store.bind(
        &name_of(kind, id),
        &digest,
        vec![("kind".to_string(), kind.to_string())],
    )
}

/// What an artifact is called in the store. The kind is in it, since two kinds
/// can honestly share an id.
fn name_of(kind: &str, id: &str) -> String {
    format!("artifact:{kind}:{id}")
}
