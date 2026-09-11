//! Where every arguable number lives, together and in one place.

/// The bounds a [`verdict`](crate::verdict) is taken at: the whole of the
/// opinion, as data, so a record can be judged again with other numbers.
#[derive(Debug, Clone, PartialEq)]
pub struct Thresholds {
    /// Below this parameter-gradient norm, nothing is being learnt here.
    pub grad_low: f64,
    /// Above it, the next step will not be a step.
    pub grad_high: f64,
    /// A value this close to zero counts as off.
    pub dead_eps: f64,
    /// More of the output than this being off, on any one step, is dead.
    pub dead_frac: f64,
    /// A value this large counts as pinned.
    pub saturated_at: f64,
    /// More of the output than this being pinned, on any one step, is saturated.
    pub saturated_frac: f64,
    /// Below this update-to-weight ratio a node will not arrive; healthy is `1e-3`.
    pub update_low: f64,
    /// And above it, each step throws away where it was.
    pub update_high: f64,
    /// A channel whose mean normalised activation is under this is dormant
    /// (Sokar et al., ICML 2023).
    pub dormant_tau: f64,
    /// This much of a layer dormant is half of what says it is losing plasticity.
    pub dormant_frac: f64,
    /// Linear CKA above this, between two groups meant to stay apart, is
    /// leakage (Kornblith et al., 2019).
    pub leakage_cka: f64,
    /// Update stable rank below this fraction of its recent median. **`0.0`, so
    /// it never fires: measured, 3 healthy runs gave 0.69-0.71 and 6
    /// destabilised 0.43-0.86, which overlap.** Huang et al. (2026) separate
    /// them against a healthy baseline run, which one run does not have.
    pub narrowing_of_usual: f64,
    /// Below this share of what every input is worth, that one is unused. A
    /// twentieth, deliberately generous: the finding is loud and costs a week.
    pub ignored_input: f64,
    /// And above this share, one input is carrying everything.
    pub sole_reliance: f64,
    /// How fast something moves per step, relative to itself, to not be wobble.
    pub plasticity_growth: f64,
    /// How far the signal may grow where nobody normalises. **Upper side only,
    /// and that is a finding**: measured, everything that trained sat at 2.8x or
    /// below and everything that failed at 100x or above, while a signal that
    /// *shrank* a ten-thousandfold trained fine — Adam is scale-invariant.
    pub gain_drift: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            grad_low: 1e-7,
            grad_high: 1e3,
            dead_eps: 1e-7,
            dead_frac: 0.95,
            saturated_at: 50.0,
            saturated_frac: 0.5,
            update_low: 1e-4,
            update_high: 1e-2,
            dormant_tau: 0.1,
            dormant_frac: 0.5,
            leakage_cka: 0.95,
            narrowing_of_usual: 0.0,
            ignored_input: 0.05,
            sole_reliance: 0.9,
            plasticity_growth: 1e-3,
            gain_drift: 10.0,
        }
    }
}
