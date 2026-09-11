//! What can be wrong. The vocabulary of a diagnosis.

use std::fmt;

/// One thing that looks wrong with a node. Every variant is an **opinion at a
/// threshold**, never a fact: the facts are in the record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Flag {
    /// A number stopped being a number. Nothing below it means anything.
    Nan,
    /// Or stopped being finite.
    Inf,
    /// Gradients so small this node is not trained. Read as a profile over
    /// depth, not per node: the early layers go quiet while the last learns.
    Vanishing,
    /// The parameter gradients are so large the next step will not be a step.
    Exploding,
    /// The signal grew over a stretch nobody normalises. One-sided by
    /// measurement: a signal that *shrank* trains fine, Adam being scale-invariant.
    MissingNormalisation,
    /// Most of the output is zero on at least one step. Read off the **maximum**:
    /// a layer that dies one step in four is dead, and a mean hides it.
    Dead,
    /// Most of the output is pinned where the derivative is nothing, by maximum too.
    Saturated,
    /// Moving too little against its own weights to arrive; healthy is `1e-3`.
    Stalled,
    /// Moving so much that each step throws away where it was.
    Overstepping,
    /// How many channels are dead. Apart from [`Flag::Dead`]: a live layer with
    /// a quarter of its width idle is a width problem, not a layer problem.
    DeadChannels(usize),
    /// How many channels are **alive and never asked for** — gradient starvation,
    /// which a dormant channel is not: that one computes nothing to be ignored.
    IgnoredChannels(usize),
    /// Two groups meant to stay apart carry the same information, by linear CKA.
    Leakage,
    /// The update collapsed into a few directions, thousands of steps before
    /// the loss moves. Off by default — see `Thresholds::narrowing_of_usual`.
    Narrowing,
    /// An input the model is not using: a healthy network can ignore one all
    /// afternoon without another flag firing.
    IgnoredInput(String),
    /// One input carries everything. Not a failure — but worth knowing before
    /// the day that channel is missing.
    SoleReliance(String),
    /// Weights growing, rank falling and units going quiet **all three at once**,
    /// which is what tells a stopped network from one that is training.
    LosingPlasticity,
}

impl Flag {
    /// The word a record keeps and somebody greps for.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Nan => "NAN",
            Self::Inf => "INF",
            Self::Vanishing => "VANISHING",
            Self::Exploding => "EXPLODING",
            Self::Dead => "DEAD",
            Self::Saturated => "SATURATED",
            Self::Stalled => "STALLED",
            Self::Overstepping => "OVERSTEPPING",
            Self::DeadChannels(_) => "DEAD_CHANNELS",
            Self::IgnoredChannels(_) => "IGNORED_CHANNELS",
            Self::IgnoredInput(_) => "IGNORED_INPUT",
            Self::SoleReliance(_) => "SOLE_RELIANCE",
            Self::MissingNormalisation => "MISSING_NORMALISATION",
            Self::Leakage => "LEAKAGE",
            Self::Narrowing => "NARROWING",
            Self::LosingPlasticity => "LOSING_PLASTICITY",
        }
    }

    /// Which family of trouble this is, so a figure can colour by it. Grouped by
    /// **what to do** and not by what was measured.
    pub fn family(&self) -> &'static str {
        match self {
            Self::Nan | Self::Inf => "numeric",
            Self::Vanishing | Self::Exploding | Self::MissingNormalisation => "signal",
            Self::Dead | Self::Saturated => "activation",
            Self::Stalled | Self::Overstepping => "step",
            Self::DeadChannels(_)
            | Self::IgnoredChannels(_)
            | Self::Leakage
            | Self::Narrowing
            | Self::LosingPlasticity => "capacity",
            Self::IgnoredInput(_) | Self::SoleReliance(_) => "data",
        }
    }

    /// What to do about it: part of the flag, since bound and advice are one opinion.
    pub fn about(&self) -> &'static str {
        match self {
            Self::Nan => "a number stopped being one; every metric below this is meaningless",
            Self::Inf => "something overflowed; look at the step before this one",
            Self::Vanishing => {
                "this node is barely being trained — look at the depth profile, not at this node \
                 alone: it is the early layers that go quiet first"
            }
            Self::Exploding => "the next step will not be a step; clip, or lower the rate",
            Self::Dead => {
                "most of the output is zero on at least one step; the non-linearity or \
                           the init is cutting everything off"
            }
            Self::Saturated => "most of the output is pinned where the derivative is nothing",
            Self::Stalled => {
                "the update is tiny next to the weights; the rate is too low for \
                              this node, or nothing is reaching it"
            }
            Self::Overstepping => "each step throws away where it was; the rate is too high",
            Self::DeadChannels(_) => {
                "part of the width is doing nothing — a width problem, not a \
                                      layer problem"
            }
            Self::IgnoredChannels(_) => {
                "these channels compute something nobody asks for; the \
                                         gradient never comes back for them"
            }
            Self::IgnoredInput(_) => {
                "the model is not using this input: taking it away costs nothing. If this is \
                 the channel the work is about, nothing in the network is the problem"
            }
            Self::SoleReliance(_) => {
                "one input carries everything and nothing else would take over if it went"
            }
            Self::MissingNormalisation => {
                "the signal grows over a stretch with nothing normalising it; the first \
                 step will be taken on numbers this size"
            }
            Self::Leakage => "two groups meant to stay apart carry the same information",
            Self::Narrowing => {
                "the update has collapsed into a few directions; this moves long \
                                before the loss does"
            }
            Self::LosingPlasticity => {
                "weights growing, rank falling, units going quiet — it is \
                                       losing the ability to learn anything new"
            }
        }
    }
}

impl fmt::Display for Flag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeadChannels(n) | Self::IgnoredChannels(n) => write!(f, "{}({n})", self.name()),
            Self::IgnoredInput(what) | Self::SoleReliance(what) => {
                write!(f, "{}({what})", self.name())
            }
            _ => f.write_str(self.name()),
        }
    }
}
