//! A broker inside the client's own process: the deployment that needs no
//! platform and no head node, on the same path as the others.
//!
//! One thread, and it must not become a hang — every channel operation maps to
//! `Unanswered::Gone` and never an `unwrap`, which is why `served_by` is public:
//! the one failure worth testing needs a desk that fails.

use crate::{Ask, Host, Path, Reply, Unreadable};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;
use std::sync::mpsc::{Sender, channel};
use std::thread::JoinHandle;

/// A broker running on a thread of this process.
pub struct Embedded {
    /// The way in, locked so a wave's branches do not share a conversation. `Option`
    /// so `Drop` releases it **before** joining, or each waits for the other.
    desk: Mutex<Option<Sender<Errand>>>,
    /// Whether the session is open. Once per broker, not per host: a greeting belongs
    /// to the conversation.
    greeted: Mutex<bool>,
    /// So the thread is joined rather than left behind; `Option` so `Drop` can take it.
    thread: Option<JoinHandle<()>>,
}

/// One question and where its answer goes, in bytes, as a socket would carry it.
struct Errand {
    asked: Vec<u8>,
    back: Sender<Vec<u8>>,
}

impl Embedded {
    /// A broker that knows where these hosts are. The listing is fixed at opening and
    /// owned by the thread, so nothing locks it and nothing can disagree.
    pub fn open(listing: impl IntoIterator<Item = (Host, Path)>) -> Self {
        let listing: BTreeMap<Host, Path> = listing.into_iter().collect();
        Self::served_by(move |ask| answer(&listing, ask))
    }

    /// A broker whose answers come from `desk`. Public so a desk that fails can be
    /// stood up: the worst this type can do is turn a panic into a hang.
    pub fn served_by(mut desk: impl FnMut(Ask) -> Reply + Send + 'static) -> Self {
        let (to_desk, errands) = channel::<Errand>();
        let thread = std::thread::Builder::new()
            .name("soma-broker".into())
            .spawn(move || {
                // Ends when the last sender goes: no stop message to forget to send.
                for errand in errands {
                    let reply = match Ask::from_bytes(&errand.asked) {
                        Ok(ask) => desk(ask),
                        // Not a panic: somebody spoke a language this does not read.
                        Err(why) => Reply::Refused(why.to_string()),
                    };
                    let said = reply
                        .to_bytes()
                        .unwrap_or_else(|why| unanswerable(&why.to_string()));
                    // The client may have stopped waiting. That is its business.
                    let _ = errand.back.send(said);
                }
            })
            .expect("a broker needs one thread, and the OS would not give one");
        Self {
            desk: Mutex::new(Some(to_desk)),
            greeted: Mutex::new(false),
            thread: Some(thread),
        }
    }

    /// Opens the session if it was not open. Idempotent, so whoever needs a rendezvous
    /// calls it without knowing who else did.
    pub fn greet(&self) -> Result<(), Unanswered> {
        let mut greeted = match self.greeted.lock() {
            Ok(greeted) => greeted,
            Err(poisoned) => poisoned.into_inner(),
        };
        if *greeted {
            return Ok(());
        }
        match self.ask(&Ask::hello())? {
            Reply::Welcome { .. } => {
                *greeted = true;
                Ok(())
            }
            Reply::Refused(why) => Err(Unanswered::Refused(why)),
            other => Err(Unanswered::BesideThePoint(format!(
                "greeting it answered {other:?}"
            ))),
        }
    }

    /// Says something and waits for the answer. `Ask::Done` has none and is refused
    /// rather than waited on, which would be the hang this type avoids.
    pub fn ask(&self, ask: &Ask) -> Result<Reply, Unanswered> {
        if let Ask::Done { .. } = ask {
            return Err(Unanswered::NoAnswerToThat);
        }
        let (back, answered) = channel();
        self.post(ask, back)?;
        let said = answered.recv().map_err(|_| Unanswered::Gone)?;
        Reply::from_bytes(&said).map_err(Unanswered::Garbled)
    }

    /// Lets a rendezvous go. Nothing here holds anything; sent anyway, since the same
    /// client code talks to a broker that does.
    pub fn done(&self, host: &Host) -> Result<(), Unanswered> {
        let (back, _) = channel();
        self.post(&Ask::Done { host: host.clone() }, back)
    }

    fn post(&self, ask: &Ask, back: Sender<Vec<u8>>) -> Result<(), Unanswered> {
        let asked = ask.to_bytes().map_err(Unanswered::Garbled)?;
        let desk = match self.desk.lock() {
            Ok(desk) => desk,
            // A poisoned lock is a panic somebody already heard about.
            Err(poisoned) => poisoned.into_inner(),
        };
        desk.as_ref()
            .ok_or(Unanswered::Gone)?
            .send(Errand { asked, back })
            .map_err(|_| Unanswered::Gone)
    }
}

/// What an embedded broker answers. A free function, so the listing is the thread's.
fn answer(listing: &BTreeMap<Host, Path>, ask: Ask) -> Reply {
    match ask {
        Ask::Hello { protocol, .. } => Reply::to_greeting(protocol),
        Ask::Reach { host, .. } => match listing.get(&host) {
            Some(path) => Reply::Met {
                path: path.clone(),
                // No policy here, so nothing is taking it back.
                good_for: None,
            },
            // Naming what it knows: the usual cause is a typo in an `.at()`.
            None => Reply::Unreachable(match listing.is_empty() {
                true => format!(
                    "the graph sends work to `{host}` and this broker has no hosts listed at all"
                ),
                false => format!(
                    "the graph sends work to `{host}`, which this broker does not know; it knows {}",
                    listing
                        .keys()
                        .map(|known| format!("`{known}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            }),
        },
        // Nothing to release, and nobody is listening for the answer.
        Ask::Done { .. } => Reply::Welcome {
            protocol: crate::PROTOCOL,
        },
    }
}

/// The last resort when even the refusal will not encode, since an `unwrap` here
/// is a client that waits forever.
fn unanswerable(why: &str) -> Vec<u8> {
    Reply::Refused(format!(
        "the broker could not put its own answer into bytes: {why}"
    ))
    .to_bytes()
    .unwrap_or_default()
}

impl Drop for Embedded {
    /// Releases the channel, then joins. In that order, or each waits for the other.
    fn drop(&mut self) {
        // A poisoned lock is a panic somebody already heard about.
        let mut desk = match self.desk.lock() {
            Ok(desk) => desk,
            Err(poisoned) => poisoned.into_inner(),
        };
        desk.take();
        if let Some(thread) = self.thread.take() {
            // A thread that panicked is already reported: whoever was waiting
            // got `Gone`. Panicking here in turn would only lose that.
            let _ = thread.join();
        }
    }
}

/// Why an ask got no answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unanswered {
    /// The broker's thread is not there any more: it ended, or it panicked.
    /// Either way there is nobody to answer, which is a thing to be told rather
    /// than a thing to wait for.
    Gone,
    /// The bytes were not a message, in one direction or the other.
    Garbled(Unreadable),
    /// [`Ask::Done`] is the one message with no answer. Waiting for one is the
    /// hang this refuses to perform.
    NoAnswerToThat,
    /// The broker will not open a session, and here is why. Belongs to the
    /// session: after it there is nothing to retry.
    Refused(String),
    /// It answered something that does not answer what was asked. Not a failure
    /// of the errand but of the vocabulary — the two sides do not agree about
    /// what this conversation is.
    BesideThePoint(String),
}

impl fmt::Display for Unanswered {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gone => f.write_str(
                "the broker is not answering: its thread ended or panicked. Nothing was \
                 placed, so nothing is half-done — open another one",
            ),
            Self::Garbled(why) => write!(f, "{why}"),
            Self::NoAnswerToThat => f.write_str(
                "`Done` is the one message a broker does not answer; send it with `done` \
                 rather than waiting for something that is not coming",
            ),
            Self::Refused(why) => write!(f, "the broker does not open a session: {why}"),
            Self::BesideThePoint(what) => write!(
                f,
                "the broker answered something beside the point: {what}. The two sides do \
                 not agree about what this conversation is"
            ),
        }
    }
}

impl std::error::Error for Unanswered {}
