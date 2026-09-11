//! What a node was built with, written down.
//!
//! The other half of a key: `Embed(512)` and `Embed(64)` are one class and two
//! answers, so without this they share a name and the second is handed the
//! first one's value, with no error and no warning.
//!
//! Deliberately **not** `Debug`. A key is computed on a client and again on a
//! worker, so a text that differs between processes is a cache that never hits.
//! A `HashMap`'s `Debug` is its iteration order and that is seeded per process:
//! measured, eight runs gave eight texts. Every impl here is stable across
//! processes, and a type with no impl does not compile — which is stricter than
//! failing at run time, and stricter than Python, which fails when the graph is
//! declared.

/// Something that can go into a declaration: faithfully, and **identically in
/// another process**.
pub trait Declare {
    /// This value as text.
    fn declared(&self) -> String;
}

macro_rules! plainly {
    ($($t:ty),*) => { $(
        impl Declare for $t {
            fn declared(&self) -> String {
                format!("{self:?}")
            }
        }
    )* };
}

plainly!(
    bool, char, u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64, String,
    &str
);

impl<T: Declare + ?Sized> Declare for &T {
    fn declared(&self) -> String {
        (**self).declared()
    }
}

impl<T: Declare> Declare for Option<T> {
    fn declared(&self) -> String {
        match self {
            Some(inner) => inner.declared(),
            None => "None".to_string(),
        }
    }
}

impl<T: Declare> Declare for Vec<T> {
    fn declared(&self) -> String {
        listed(self.iter().map(Declare::declared), "[", "]")
    }
}

impl<T: Declare> Declare for [T] {
    fn declared(&self) -> String {
        listed(self.iter().map(Declare::declared), "[", "]")
    }
}

/// Sorted, like every unordered container here: what a set *is* does not depend
/// on the order it iterates, and that order changes between processes.
impl<T: Declare> Declare for std::collections::HashSet<T> {
    fn declared(&self) -> String {
        sorted(self.iter().map(Declare::declared))
    }
}

impl<T: Declare> Declare for std::collections::BTreeSet<T> {
    fn declared(&self) -> String {
        sorted(self.iter().map(Declare::declared))
    }
}

impl<K: Declare, V: Declare> Declare for std::collections::HashMap<K, V> {
    fn declared(&self) -> String {
        sorted(self.iter().map(pair))
    }
}

impl<K: Declare, V: Declare> Declare for std::collections::BTreeMap<K, V> {
    fn declared(&self) -> String {
        sorted(self.iter().map(pair))
    }
}

fn pair<K: Declare, V: Declare>((key, value): (&K, &V)) -> String {
    format!("{}: {}", key.declared(), value.declared())
}

fn sorted(written: impl Iterator<Item = String>) -> String {
    let mut all: Vec<String> = written.collect();
    all.sort();
    listed(all.into_iter(), "{", "}")
}

fn listed(written: impl Iterator<Item = String>, open: &str, close: &str) -> String {
    let all: Vec<String> = written.collect();
    format!("{open}{}{close}", all.join(", "))
}

/// One field of a declaration, named. What [`somatize!`](crate::somatize) writes
/// for each field it is given.
pub fn wrote(name: &str, value: &impl Declare) -> String {
    format!("{name}={}", value.declared())
}
