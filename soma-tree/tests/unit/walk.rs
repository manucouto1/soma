//! What folds when a line is drawn: the only part of a walk that is a rule.

use somatize_tree::journal::Verdict;
use somatize_tree::moves::Course;
use somatize_tree::walk::folds;

#[test]
fn what_somebody_decided_to_drop_folds() {
    assert!(folds(Some(Course::Abandon), None, false));
    assert!(folds(Some(Course::Superseded), None, false));
}

#[test]
fn what_nobody_decided_does_not_fold() {
    // Folding answers a tree of forty variants not reading, not anything being spare.
    assert!(!folds(None, None, false));
    assert!(!folds(Some(Course::Pursue), None, false));
}

#[test]
fn what_somebody_judged_wrong_does_not_fold() {
    // An `invalid` doubts the measurement the decision leaned on: hiding it hides
    // the very reason to look again.
    assert!(!folds(Some(Course::Abandon), Some(Verdict::Invalid), false));
}

#[test]
fn nor_what_inherits_that_doubt() {
    // The same one level down, which is why this is not decidable from one commit.
    assert!(!folds(Some(Course::Abandon), None, true));
}

#[test]
fn having_looked_and_found_nothing_does_not_unfold_it() {
    // `sound` means somebody looked: no new reason to come back, so it stands.
    assert!(folds(Some(Course::Abandon), Some(Verdict::Sound), false));
}
