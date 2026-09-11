//! A store that is a bucket, behind the `s3` feature: TLS and an XML parser are
//! eighty crates a directory does not need.
//!
//! The **same store** as a directory — same layout, same JSON — so one syncs onto
//! the other. What differs: `claim` is a conditional PUT with the header signed,
//! and a scan costs a round trip per name, so `bound()` fans out over threads.

use crate::store::{read_record, record};
use crate::{Bound, Digest, Meta, Store, StoreError};
use rusty_s3::Bucket as Addressed;
use rusty_s3::actions::{DeleteObject, GetObject, ListObjectsV2, S3Action};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

pub use rusty_s3::{Credentials, UrlStyle};

/// How long a signed URL is good for. Short: it is used at once and never handed on.
const SIGNED_FOR: Duration = Duration::from_secs(300);

/// How many names a scan reads at once, so its latency does not grow with the study.
const AT_ONCE: usize = 16;

/// So two probes from this process never pick the same key.
static PROBES: AtomicU64 = AtomicU64::new(0);

/// A store kept on a bucket.
pub struct Bucket {
    addressed: Addressed,
    credentials: Credentials,
    agent: ureq::Agent,
}

impl Bucket {
    /// The store on this bucket. `style` says whether it goes in the host or the path.
    /// **Two round trips on the way in**, proving a conditional write is conditional.
    pub fn at(
        endpoint: &str,
        bucket: &str,
        region: &str,
        style: UrlStyle,
        credentials: Credentials,
    ) -> Result<Self, StoreError> {
        let parsed = endpoint
            .parse()
            .map_err(|e| StoreError::Io(format!("`{endpoint}` is not a URL: {e}")))?;
        let addressed = Addressed::new(parsed, style, bucket.to_string(), region.to_string())
            .map_err(|e| StoreError::Io(format!("that is not a bucket this can address: {e}")))?;
        let agent = ureq::Agent::config_builder()
            // A 412 is `claim` saying somebody got there first, not a failure.
            .http_status_as_error(false)
            .build()
            .into();
        let store = Self {
            addressed,
            credentials,
            agent,
        };
        store.checks()?;
        Ok(store)
    }

    /// Whether a conditional write is conditional here. An endpoint that takes
    /// `If-None-Match: *` and writes anyway makes every `claim` answer `true`.
    fn checks(&self) -> Result<(), StoreError> {
        let key = format!(
            "probe/{}-{}",
            std::process::id(),
            PROBES.fetch_add(1, Ordering::Relaxed)
        );
        let taken = self.put_if_absent(&key, b"probe")?;
        let again = self.put_if_absent(&key, b"probe");
        let _ = self.delete(&key);
        match (taken, again?) {
            (true, false) => Ok(()),
            (true, true) => Err(StoreError::Io(
                "this endpoint took the same name twice, so `If-None-Match` is not \
                 honoured here. Handing work out over it would give the same trial \
                 to every machine and say nothing — use a service that supports \
                 conditional writes (AWS S3, R2, a recent MinIO)"
                    .into(),
            )),
            (false, _) => Err(StoreError::Io(
                "the probe key was already taken, which should be impossible: \
                 something else is writing under `probe/` in this bucket"
                    .into(),
            )),
        }
    }

    /// Where a blob's bytes live, under the same split a directory uses.
    fn blob(&self, digest: &Digest) -> String {
        let (head, rest) = digest.path();
        format!("blobs/{head}/{rest}")
    }

    /// Where a name's record lives: by the digest of the name, as on a filesystem.
    fn record(&self, name: &str) -> String {
        let (head, rest) = Digest::of(name.as_bytes()).path();
        format!("names/{head}/{rest}")
    }

    /// Writes these bytes at that key, whatever is there.
    fn put(&self, key: &str, bytes: &[u8]) -> Result<(), StoreError> {
        let action = self.addressed.put_object(Some(&self.credentials), key);
        let url = action.sign(SIGNED_FOR);
        let answer = self
            .agent
            .put(url.as_str())
            .send(bytes)
            .map_err(|e| StoreError::Io(format!("`{key}` could not be written: {e}")))?;
        expected(answer.status().as_u16(), key, "written")
    }

    /// Writes them only if that key is free. The header is signed as well as sent, so
    /// an endpoint cannot receive the request without the condition on it.
    fn put_if_absent(&self, key: &str, bytes: &[u8]) -> Result<bool, StoreError> {
        let mut action = self.addressed.put_object(Some(&self.credentials), key);
        action.headers_mut().insert("if-none-match", "*");
        let url = action.sign(SIGNED_FOR);
        let answer = self
            .agent
            .put(url.as_str())
            .header("if-none-match", "*")
            .send(bytes)
            .map_err(|e| StoreError::Io(format!("`{key}` could not be claimed: {e}")))?;
        match answer.status().as_u16() {
            // The name was free and is now this caller's.
            200..=299 => Ok(true),
            // Taken. `409` because some services answer the race that way.
            412 | 409 => Ok(false),
            other => Err(StoreError::Io(format!(
                "`{key}` could not be claimed: the endpoint answered {other}"
            ))),
        }
    }

    /// What is at that key, or `None` if nothing is.
    fn fetch(&self, key: &str) -> Result<Option<Vec<u8>>, StoreError> {
        let action: GetObject<'_> = self.addressed.get_object(Some(&self.credentials), key);
        let url = action.sign(SIGNED_FOR);
        let mut answer = self
            .agent
            .get(url.as_str())
            .call()
            .map_err(|e| StoreError::Io(format!("`{key}` could not be read: {e}")))?;
        match answer.status().as_u16() {
            404 => Ok(None),
            200..=299 => answer
                .body_mut()
                .read_to_vec()
                .map(Some)
                .map_err(|e| StoreError::Io(format!("`{key}` came back broken: {e}"))),
            other => Err(StoreError::Io(format!(
                "`{key}` could not be read: the endpoint answered {other}"
            ))),
        }
    }

    /// Removes that key. Only the probe uses it, and a leftover is no reason to refuse.
    fn delete(&self, key: &str) -> Result<(), StoreError> {
        let action: DeleteObject<'_> = self.addressed.delete_object(Some(&self.credentials), key);
        let url = action.sign(SIGNED_FOR);
        self.agent
            .delete(url.as_str())
            .call()
            .map_err(|e| StoreError::Io(format!("`{key}` could not be removed: {e}")))?;
        Ok(())
    }

    /// Every key under that prefix, following the continuation.
    fn keys(&self, prefix: &str) -> Result<Vec<String>, StoreError> {
        let mut all = Vec::new();
        let mut carry_on: Option<String> = None;
        loop {
            let mut action: ListObjectsV2<'_> =
                self.addressed.list_objects_v2(Some(&self.credentials));
            action.with_prefix(prefix.to_string());
            if let Some(token) = &carry_on {
                action.with_continuation_token(token.clone());
            }
            let url = action.sign(SIGNED_FOR);
            let mut answer = self
                .agent
                .get(url.as_str())
                .call()
                .map_err(|e| StoreError::Io(format!("the bucket could not be listed: {e}")))?;
            expected(answer.status().as_u16(), prefix, "listed")?;
            let said = answer
                .body_mut()
                .read_to_string()
                .map_err(|e| StoreError::Io(format!("the listing came back broken: {e}")))?;
            let page = ListObjectsV2::parse_response(&said)
                .map_err(|e| StoreError::Corrupt(format!("that listing cannot be read: {e}")))?;
            all.extend(page.contents.into_iter().map(|each| each.key));
            match page.next_continuation_token {
                Some(token) => carry_on = Some(token),
                None => return Ok(all),
            }
        }
    }

    /// Reads many keys at once, in order. Threads, because S3 has no batch read — but
    /// the round trips need not happen one after another.
    fn fetch_many(&self, keys: &[String]) -> Result<Vec<Option<Vec<u8>>>, StoreError> {
        let mut out = Vec::with_capacity(keys.len());
        for batch in keys.chunks(AT_ONCE) {
            let answers: Vec<_> = thread::scope(|scope| {
                let running: Vec<_> = batch
                    .iter()
                    .map(|key| scope.spawn(move || self.fetch(key)))
                    .collect();
                running
                    .into_iter()
                    .map(|one| {
                        one.join().unwrap_or_else(|_| {
                            Err(StoreError::Io("a read did not come back".into()))
                        })
                    })
                    .collect()
            });
            for answer in answers {
                out.push(answer?);
            }
        }
        Ok(out)
    }
}

impl Store for Bucket {
    fn put(&self, bytes: &[u8]) -> Result<Digest, StoreError> {
        let digest = Digest::of(bytes);
        // Content addressing: the same bytes under the same name, so no condition.
        Bucket::put(self, &self.blob(&digest), bytes)?;
        Ok(digest)
    }

    fn get(&self, digest: &Digest) -> Result<Option<Vec<u8>>, StoreError> {
        self.fetch(&self.blob(digest))
    }

    fn bind(&self, name: &str, digest: &Digest, meta: Meta) -> Result<(), StoreError> {
        Bucket::put(self, &self.record(name), &record(name, digest, meta)?)
    }

    fn claim(&self, name: &str, digest: &Digest, meta: Meta) -> Result<bool, StoreError> {
        self.put_if_absent(&self.record(name), &record(name, digest, meta)?)
    }

    fn resolve(&self, name: &str) -> Result<Option<Bound>, StoreError> {
        match self.fetch(&self.record(name))? {
            Some(bytes) => read_record(&bytes).map(Some),
            None => Ok(None),
        }
    }

    fn resolve_many(&self, names: &[&str]) -> Result<Vec<Option<Bound>>, StoreError> {
        let keys: Vec<String> = names.iter().map(|name| self.record(name)).collect();
        self.fetch_many(&keys)?
            .into_iter()
            .map(|found| found.as_deref().map(read_record).transpose())
            .collect()
    }

    fn get_many(&self, digests: &[&Digest]) -> Result<Vec<Option<Vec<u8>>>, StoreError> {
        let keys: Vec<String> = digests.iter().map(|digest| self.blob(digest)).collect();
        self.fetch_many(&keys)
    }

    fn bound(&self) -> Result<Vec<Bound>, StoreError> {
        let keys = self.keys("names/")?;
        let mut all: Vec<Bound> = self
            .fetch_many(&keys)?
            .into_iter()
            .flatten()
            .map(|bytes| read_record(&bytes))
            .collect::<Result<_, _>>()?;
        // By time, and by name within a second: the order a directory answers in.
        all.sort_by(|a, b| (a.when, &a.name).cmp(&(b.when, &b.name)));
        Ok(all)
    }
}

/// Turns anything but a success into the error naming the key and the operation.
fn expected(status: u16, what: &str, doing: &str) -> Result<(), StoreError> {
    match status {
        200..=299 => Ok(()),
        other => Err(StoreError::Io(format!(
            "`{what}` could not be {doing}: the endpoint answered {other}"
        ))),
    }
}
