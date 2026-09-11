//! Which way is better: nothing in a number says which, so everything here that
//! compares two results is told, by the piece that compares.

use std::fmt;
use std::str::FromStr;

/// Which way is better.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Goal {
    /// Smaller is better: a loss, an error, a runtime.
    Minimize,
    /// Larger is better: an accuracy, an F1, a reward.
    Maximize,
}

impl Goal {
    /// Whether `one` beats `than`, strictly, so a trial that ties is never pruned.
    pub fn better(&self, one: f64, than: f64) -> bool {
        match self {
            Self::Minimize => one < than,
            Self::Maximize => one > than,
        }
    }

    /// The best of them, skipping values that are not numbers.
    pub fn best_of(&self, values: &[f64]) -> Option<f64> {
        values
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .reduce(|best, v| if self.better(v, best) { v } else { best })
    }
}

impl FromStr for Goal {
    type Err = GoalError;

    /// `min` or `max`, so a typo is caught before a search optimises backwards.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "min" => Ok(Self::Minimize),
            "max" => Ok(Self::Maximize),
            _ => Err(GoalError::Unknown(s.to_string())),
        }
    }
}

/// Why that does not say which way is better.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalError {
    /// We do not know that direction.
    Unknown(String),
}

impl fmt::Display for GoalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(said) => write!(
                f,
                "`{said}` does not say which way is better: write `min` for a loss                  or `max` for an accuracy"
            ),
        }
    }
}

impl std::error::Error for GoalError {}

impl fmt::Display for Goal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Minimize => f.write_str("min"),
            Self::Maximize => f.write_str("max"),
        }
    }
}
