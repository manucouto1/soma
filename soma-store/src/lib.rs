//! Where what is worth keeping is kept: **blobs** by the digest of their content,
//! and **names** pointing at them. Two maps, because a cache key is the hash of a
//! recipe and is known before the value it names exists.
//!
//! A blob is written once; a binding is a small record written by atomic rename,
//! which is what lets a network folder be shared with no lock server — and turned
//! out to work unchanged against a bucket.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod cache;
mod digest;
mod local;
mod recorder;
#[cfg(feature = "s3")]
mod s3;
mod store;

pub use cache::{Cache, bytes_of, name_of, value_of};
pub use digest::Digest;
pub use local::Local;
pub use recorder::Recorder;
#[cfg(feature = "s3")]
pub use s3::{Bucket, Credentials, UrlStyle};
pub use store::{Bound, Meta, Store, StoreError};
