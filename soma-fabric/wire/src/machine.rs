//! What a machine says about itself: the one thing no record can derive.
//!
//! Its own vocabulary, crossing as `(kind, pairs)` inside `Fact::Said`, so the
//! engine never learns what a load average is. Read and never judged — thresholds
//! are opinions and live in `health/`.

use somatize_core::Fact;
use std::time::Duration;

/// A snapshot of one machine, every field measured at the same instant. `None` is
/// nobody measured it, never zero.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Machine {
    /// How long this process has been up, by a monotonic clock: two machines' wall
    /// clocks disagree by minutes on a cluster.
    pub up: Duration,
    /// The run queue over the cores, since a load of 8 is a busy laptop and an idle
    /// compute node. `cores` is beside it to undo the division.
    pub busy: Option<f64>,
    /// How many cores it divided by.
    pub cores: Option<usize>,
    /// What fraction of memory is in use, against what is **available**: counting page
    /// cache as used reads a healthy machine as full.
    pub memory: Option<f64>,
    /// How many slices this worker has run since it started.
    pub served: u64,
    /// What the machine calls itself, not the name the graph gave it — `w1` is the
    /// client's word, and a reading written to a store has no client to attribute it.
    pub id: String,
}

impl Machine {
    /// A reading of the machine this runs on. Everything comes from `/proc`, so
    /// elsewhere the fields are `None` and say so.
    pub fn here(up: Duration, served: u64) -> Self {
        let cores = std::thread::available_parallelism()
            .map(|one| one.get())
            .ok();
        Self {
            up,
            busy: load().zip(cores).map(|(load, cores)| load / cores as f64),
            cores,
            memory: memory(),
            served,
            id: mine(),
        }
    }

    /// This reading as the fact that crosses. A field not measured is **absent**, so a
    /// reader can tell *this kernel does not say* from *nothing is running*.
    pub fn said(&self) -> Fact {
        let mut pairs = vec![
            ("up_us".into(), self.up.as_micros().to_string()),
            ("served".into(), self.served.to_string()),
        ];
        if !self.id.is_empty() {
            pairs.push(("id".into(), self.id.clone()));
        }
        for (name, what) in [("busy", self.busy), ("memory", self.memory)] {
            if let Some(one) = what.filter(|one| one.is_finite()) {
                pairs.push((name.into(), format!("{one:.4}")));
            }
        }
        if let Some(cores) = self.cores {
            pairs.push(("cores".into(), cores.to_string()));
        }
        Fact::Said {
            kind: "machine".into(),
            pairs,
        }
    }

    /// A reading, back out of the pairs `said` wrote. Here, or the two halves of one
    /// format drift in two crates.
    pub fn read(pairs: &[(String, String)]) -> Self {
        Self {
            // Zero here only: these are counted by the process, not measured off a kernel.
            up: Duration::from_micros(parsed(pairs, "up_us").unwrap_or(0)),
            busy: parsed(pairs, "busy"),
            cores: parsed(pairs, "cores"),
            memory: parsed(pairs, "memory"),
            served: parsed(pairs, "served").unwrap_or(0),
            id: beside(pairs, "id").unwrap_or_default().to_string(),
        }
    }
}

/// One field of a reading, if it is there.
fn beside<'p>(pairs: &'p [(String, String)], what: &str) -> Option<&'p str> {
    pairs
        .iter()
        .find(|(name, _)| name == what)
        .map(|(_, said)| said.as_str())
}

/// The same, parsed. Anything that will not is nobody having said it.
fn parsed<T: std::str::FromStr>(pairs: &[(String, String)], what: &str) -> Option<T> {
    beside(pairs, what)?.parse().ok()
}

/// Where a reading is filed: **one name per machine, rewritten**, so the store does
/// not grow and a reading that has not moved is a machine that has stopped.
pub fn filed(id: &str) -> String {
    format!("machine/{id}")
}

/// Its hostname and pid — two workers on one box would otherwise overwrite.
fn mine() -> String {
    let host = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|one| one.trim().to_string())
        .filter(|one| !one.is_empty())
        .unwrap_or_else(|| "unknown".into());
    format!("{host}-{}", std::process::id())
}

/// The one-minute run queue, out of `/proc/loadavg`.
fn load() -> Option<f64> {
    std::fs::read_to_string("/proc/loadavg")
        .ok()?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// What fraction of memory is in use, out of `/proc/meminfo`.
fn memory() -> Option<f64> {
    let said = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total: Option<f64> = None;
    let mut free: Option<f64> = None;
    for line in said.lines() {
        // A line this does not understand is skipped: one new kernel field is not fatal.
        let Some((name, rest)) = line.split_once(':') else {
            continue;
        };
        let value = rest
            .split_whitespace()
            .next()
            .and_then(|one| one.parse().ok());
        match name {
            "MemTotal" => total = value,
            "MemAvailable" => free = value,
            _ => {}
        }
    }
    let (total, free) = (total?, free?);
    (total > 0.0).then(|| (1.0 - free / total).clamp(0.0, 1.0))
}
