//! A process that gets sent work. This side.
//!
//! A worker serves one at a time: `Transport` is `Sync`, so a wave's branches
//! queue on the `Mutex` — two at once means two workers on two hosts. The session
//! opens before the first job, not at start-up.
//!
//! ```ignore
//! Worker::spawn(Command::new("./my-worker"))   // a child, over pipes
//! Worker::connect("node3:7000")                // one that was already standing
//! ```

use crate::frame;
use crate::{Answer, Artifact, Request};
use somatize_core::{Cargo, Outcome, Plan, Transport, TransportError, Watcher};
use somatize_core::{Codec, packed_all, unpacked_all};
use std::io::{self, BufReader};
use std::net::{TcpStream, ToSocketAddrs};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

/// A process that executes the slices it is sent.
pub struct Worker {
    /// The process and its two ends, held at once so two threads do not cross.
    open: Mutex<Open>,
    /// What to provision it with; `None` brings its own. Locked: set after opening.
    carries: Mutex<Option<(Artifact, String)>>,
    /// Who writes down what would not otherwise cross. `None` is the whole of Rust.
    codec: Option<Arc<dyn Codec>>,
}

struct Open {
    link: Link,
    /// The session opens once, not once per job.
    greeted: bool,
}

/// How the worker is spoken to; what changes is who started and ends the process.
enum Link {
    /// A child process, over its pipes.
    Child {
        child: Child,
        /// `Option` so closing it alone signals the child there is no more work.
        to: Option<ChildStdin>,
        from: BufReader<ChildStdout>,
    },
    /// Already standing. Two handles on one socket, to read and write without borrows.
    Socket {
        to: TcpStream,
        from: BufReader<TcpStream>,
    },
}

impl Link {
    fn send(&mut self, payload: &[u8]) -> io::Result<()> {
        match self {
            Self::Child { to, .. } => match to {
                Some(to) => frame::send(to, payload),
                None => Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "this worker is already closed",
                )),
            },
            Self::Socket { to, .. } => frame::send(to, payload),
        }
    }

    fn recv(&mut self) -> io::Result<Option<Vec<u8>>> {
        match self {
            Self::Child { from, .. } => frame::recv(from),
            Self::Socket { from, .. } => frame::recv(from),
        }
    }
}

impl Worker {
    /// Starts the process and keeps its pipes; `stderr` stays inherited, as `stdout`
    /// is the wire.
    pub fn spawn(mut command: Command) -> io::Result<Self> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let to = child.stdin.take().expect("just asked for it with `piped`");
        let from = child.stdout.take().expect("just asked for it with `piped`");
        Ok(Self::over(Link::Child {
            child,
            to: Some(to),
            from: BufReader::new(from),
        }))
    }

    /// Connects to a worker already running, which `Serving::listen` stood up.
    pub fn connect(addr: impl ToSocketAddrs) -> io::Result<Self> {
        let to = TcpStream::connect(addr)?;
        // No `Nagle`: the messages are small and go ping-pong.
        to.set_nodelay(true)?;
        let from = BufReader::new(to.try_clone()?);
        Ok(Self::over(Link::Socket { to, from }))
    }

    /// Carrying what to provision it with, and the `runtime` the far side may reject.
    pub fn carrying(self, artifact: Artifact, runtime: impl Into<String>) -> Self {
        let _ = self.offering(artifact, runtime);
        self
    }

    /// The same once built. Setting it twice is a no-op; changing an open one fails.
    pub fn offering(
        &self,
        artifact: Artifact,
        runtime: impl Into<String>,
    ) -> Result<(), TransportError> {
        let mut carries = match self.carries.lock() {
            Ok(carries) => carries,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some((already, _)) = carries.as_ref() {
            if already.id == artifact.id {
                return Ok(());
            }
            if self.greeted() {
                return Err(TransportError::new(format!(
                    "this worker already opened a session with `{}` and its catalog \
                     cannot be changed to `{}` without reconnecting",
                    already.id, artifact.id
                )));
            }
        }
        *carries = Some((artifact, runtime.into()));
        Ok(())
    }

    /// Somebody who can write down what an opaque carries, so it crosses as bytes.
    pub fn packing(mut self, codec: Arc<dyn Codec>) -> Self {
        self.codec = Some(codec);
        self
    }

    fn greeted(&self) -> bool {
        match self.open.lock() {
            Ok(open) => open.greeted,
            Err(poisoned) => poisoned.into_inner().greeted,
        }
    }

    fn over(link: Link) -> Self {
        Self {
            open: Mutex::new(Open {
                link,
                greeted: false,
            }),
            carries: Mutex::new(None),
            codec: None,
        }
    }
}

impl Open {
    /// Sends a message and reads **until an answer is terminal**, since `Saw` answers
    /// nothing — it is the worker talking while it works. Facts pass on unattributed.
    fn say(
        &mut self,
        request: &Request,
        seen: Option<&dyn Watcher>,
    ) -> Result<Answer, TransportError> {
        let payload = request
            .to_bytes()
            .map_err(|e| TransportError::new(e.to_string()))?;

        self.link.send(&payload).map_err(|e| broke(&e))?;
        loop {
            let answer = self
                .link
                .recv()
                .map_err(|e| broke(&e))?
                .ok_or_else(|| TransportError::new("the worker closed without answering"))?;
            match Answer::from_bytes(&answer).map_err(|e| TransportError::new(e.to_string()))? {
                // Read off the socket even when nobody watches, or the conversation desyncs.
                Answer::Saw(fact) => {
                    if let Some(seen) = seen {
                        seen.saw(&fact);
                    }
                }
                terminal => return Ok(terminal),
            }
        }
    }

    /// Opens the session: the artifact's name goes first, the bytes only if asked.
    fn greet(
        &mut self,
        runtime: &str,
        artifact: Option<&Artifact>,
        seen: Option<&dyn Watcher>,
    ) -> Result<(), TransportError> {
        if self.greeted {
            return Ok(());
        }
        let hello = Request::Hello {
            runtime: runtime.to_string(),
            offering: artifact.map(Artifact::label),
        };
        match self.say(&hello, seen)? {
            Answer::Ready => {}
            Answer::Send => {
                let artifact = artifact.ok_or_else(|| {
                    TransportError::new(
                        "the worker asked for an artifact and this client brings none",
                    )
                })?;
                let sending = Request::Provision {
                    bytes: artifact.bytes.clone(),
                };
                match self.say(&sending, seen)? {
                    Answer::Ready => {}
                    other => return Err(unexpected("provisioning", &other)),
                }
            }
            other => return Err(unexpected("greeting", &other)),
        }
        self.greeted = true;
        Ok(())
    }
}

impl Transport for Worker {
    fn dispatch(
        &self,
        plan: &Plan,
        cargo: &Cargo<'_>,
        seen: Option<&dyn Watcher>,
    ) -> Result<Outcome, TransportError> {
        let carries = self
            .carries
            .lock()
            .map_err(|_| TransportError::new("this worker was poisoned by an earlier panic"))?;
        let mut open = self
            .open
            .lock()
            .map_err(|_| TransportError::new("this worker was poisoned by an earlier panic"))?;

        match carries.as_ref() {
            Some((artifact, runtime)) => open.greet(runtime, Some(artifact), seen)?,
            None => open.greet("rust", None, seen)?,
        }
        drop(carries);

        // Before the message is built, so `to_bytes` sees bytes where a codec ran.
        let (input, known) = match self.codec.as_deref() {
            None => (cargo.input.clone(), cargo.known.to_vec()),
            Some(codec) => (
                codec.packed(cargo.input).map_err(as_transport_error)?,
                packed_all(codec, cargo.known).map_err(as_transport_error)?,
            ),
        };
        // Only this plan's nodes, and `detached` so the worker does not read
        // its own work as somebody else's.
        let slice = cargo
            .graph
            .slice(plan.steps().map(|step| step.node))
            .detached();
        let work = Request::Work {
            plan: plan.clone(),
            input,
            known,
            keys: cargo.keys.to_vec(),
            slice,
        };
        match open.say(&work, seen)? {
            Answer::Done(outcome) => match self.codec.as_deref() {
                None => Ok(outcome),
                Some(codec) => live(codec, outcome),
            },
            Answer::Failed(why) => Err(TransportError::new(why)),
            other => Err(unexpected("working", &other)),
        }
    }
}

/// What came back, alive again. A failure means the two ends do not register the
/// same codecs, which is itself the answer.
fn live(codec: &dyn Codec, outcome: Outcome) -> Result<Outcome, TransportError> {
    Ok(Outcome {
        last: codec.unpacked(&outcome.last).map_err(as_transport_error)?,
        produced: unpacked_all(codec, &outcome.produced).map_err(as_transport_error)?,
        keys: outcome.keys,
    })
}

fn as_transport_error(e: somatize_core::CodecError) -> TransportError {
    TransportError::new(e.to_string())
}

/// Its answer does not match the question: the two sides disagree on the protocol.
fn unexpected(during: &str, answer: &Answer) -> TransportError {
    match answer {
        Answer::Refused(why) => {
            TransportError::new(format!("the worker does not accept the session: {why}"))
        }
        other => TransportError::new(format!(
            "while {during}, the worker answered something beside the point: {other:?}"
        )),
    }
}

/// A pipe failure almost always means the same thing.
fn broke(e: &std::io::Error) -> TransportError {
    match e.kind() {
        std::io::ErrorKind::InvalidData | std::io::ErrorKind::InvalidInput => {
            TransportError::new(e.to_string())
        }
        _ => TransportError::new(format!(
            "the conversation with the worker was cut off ({e}); usually it has \
             died — check its stderr"
        )),
    }
}

impl Drop for Worker {
    /// Ends the conversation: a child is closed and waited for, a socket just dropped.
    fn drop(&mut self) {
        let mut open = match self.open.lock() {
            Ok(open) => open,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Link::Child { child, to, .. } = &mut open.link {
            drop(to.take());
            let _ = child.wait();
        }
    }
}
