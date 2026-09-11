//! What a flag is called, and what it says to do about itself.

use somatize_health::Flag;

#[test]
fn a_flag_that_counts_something_says_how_many() {
    assert_eq!(Flag::DeadChannels(7).to_string(), "DEAD_CHANNELS(7)");
    assert_eq!(Flag::IgnoredChannels(2).to_string(), "IGNORED_CHANNELS(2)");
    assert_eq!(Flag::Vanishing.to_string(), "VANISHING");
}

#[test]
fn the_name_is_stable_whatever_it_counts() {
    // What gets grepped for: two runs must say the same word or nothing filters.
    assert_eq!(Flag::DeadChannels(7).name(), Flag::DeadChannels(2).name());
}

#[test]
fn every_flag_says_what_to_do_about_it() {
    // Part of the flag and not the drawer's, or a dashboard says what this never did.
    // Written out and not a `match` because the enum carries values and the point is
    // that every variant answers — adding one and not adding it here happened twice.
    for flag in [
        Flag::Nan,
        Flag::Inf,
        Flag::Vanishing,
        Flag::Exploding,
        Flag::Dead,
        Flag::Saturated,
        Flag::Stalled,
        Flag::Overstepping,
        Flag::DeadChannels(1),
        Flag::IgnoredChannels(1),
        Flag::MissingNormalisation,
        Flag::Leakage,
        Flag::Narrowing,
        Flag::LosingPlasticity,
        Flag::IgnoredInput("audio".into()),
        Flag::SoleReliance("audio".into()),
    ] {
        assert!(!flag.about().is_empty(), "{flag} says nothing about itself");
        assert!(
            flag.name()
                .chars()
                .all(|c| c.is_ascii_uppercase() || c == '_')
        );
    }
}
