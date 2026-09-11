//! What was measured about one node over one window.

/// The numbers a verdict is taken over, reduced over a window the caller chose.
/// **`None` is nobody measured it** — not zero and not healthy, and an `Option`
/// rather than a `NaN`, which reads the same until somebody sums a column.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Seen {
    /// Anything in the window was not a number.
    pub nan: bool,
    /// Anything in the window was not finite.
    pub inf: bool,
    /// The mean L2 norm of this node's parameter gradients.
    pub grad_norm: Option<f64>,
    /// The **largest** fraction of the output that was off, over the window.
    pub zero_frac_max: Option<f64>,
    /// The **largest** fraction that was pinned, over the window.
    pub sat_frac_max: Option<f64>,
    /// The mean ratio of a step's size to the weights it moved.
    pub update_ratio: Option<f64>,
    /// How many channels were off across the whole window.
    pub dead_channels: usize,
    /// How many were alive and never asked for.
    pub ignored_channels: usize,
    /// What fraction of the channels are dormant on Sokar's normalised score.
    pub dormancy_frac: Option<f64>,
    /// The largest linear CKA between two groups the caller declared separate.
    pub group_cka: Option<f64>,
    /// The effective rank of the representation at the end of the window.
    pub eff_rank: Option<f64>,
    /// How the effective rank is moving, per step and relative to itself.
    pub eff_rank_slope: Option<f64>,
    /// How the norm of the parameters is moving, likewise.
    pub param_norm_slope: Option<f64>,
    /// The update's stable rank: how many directions this node moved in.
    pub update_rank: Option<f64>,
    /// And what that usually was here, the only reference one run has.
    pub update_rank_usual: Option<f64>,
    /// The signal's scale against where the last normalisation upstream left
    /// it, which is structure, so it is baked in here and not in a threshold.
    pub signal_gain: Option<f64>,
    /// `sqrt(E||J^T v||^2)` from here to the output: a ratio, so it needs no target.
    /// **Raises nothing, measured**: the worst net that trained read 1.41 and the best
    /// that did not read 1.95, which is sampling and not a bound.
    pub jacobian_gain: Option<f64>,
    /// `s_max / s_rms` of that Jacobian: dynamical isometry (Pennington et al., 2017)
    /// is about the spectrum's shape, not its size. **Raises nothing either, and
    /// inverted**: 1.87 trained and 1.76 did not. What separates is a runaway.
    pub jacobian_spread: Option<f64>,
}
