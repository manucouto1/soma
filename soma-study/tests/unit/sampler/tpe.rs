//! Guided by what already worked.

use somatize_study::{Dimension, Goal, Point, Random, Setting, Space, Tpe};

fn space() -> Space {
    Space::new()
        .with(
            "lr",
            Dimension::Real {
                low: 1e-5,
                high: 1e-1,
                log: true,
            },
        )
        .unwrap()
        .with("opt", Dimension::Choice(vec!["adam".into(), "sgd".into()]))
        .unwrap()
}

fn at(lr: f64, opt: &str) -> Point {
    Point::of(vec![
        ("lr".into(), Setting::Real(lr)),
        ("opt".into(), Setting::Choice(opt.into())),
    ])
}

fn lr_of(point: &Point) -> f64 {
    match point.get("lr") {
        Some(Setting::Real(value)) => *value,
        other => panic!("a real was expected, and {other:?} arrived"),
    }
}

/// Ten finished trials: small learning rates and `adam` did well, scored as a loss.
fn history() -> Vec<(Point, Option<f64>)> {
    vec![
        (at(1.1e-5, "adam"), Some(0.10)),
        (at(2.0e-5, "adam"), Some(0.12)),
        (at(3.0e-5, "adam"), Some(0.15)),
        (at(9.0e-3, "sgd"), Some(5.00)),
        (at(1.5e-2, "sgd"), Some(6.00)),
        (at(3.0e-2, "adam"), Some(7.00)),
        (at(5.0e-2, "sgd"), Some(8.00)),
        (at(7.0e-2, "sgd"), Some(9.00)),
        (at(8.0e-2, "adam"), Some(9.50)),
        (at(9.5e-2, "sgd"), Some(9.90)),
    ]
}

fn tpe(startup: usize) -> Tpe {
    Tpe {
        goal: Goal::Minimize,
        startup,
        candidates: 24,
        quantile: 0.3,
        seed: 11,
    }
}

#[test]
fn before_it_has_anything_to_learn_from_it_is_the_random_one() {
    // Seed for seed: no second-best sampler hiding in the startup phase.
    let space = space();

    assert_eq!(
        tpe(5).ask(&space, 2, &history()[..3]),
        Random { seed: 11 }.ask(&space, 2, &[])
    );
}

#[test]
fn two_finished_trials_is_the_floor_whatever_startup_says() {
    // Below two there is nothing to split into good and bad.
    let space = space();
    let one = &history()[..1];

    assert_eq!(
        tpe(0).ask(&space, 0, one),
        Random { seed: 11 }.ask(&space, 0, &[])
    );
}

#[test]
fn it_concentrates_where_the_good_trials_were() {
    // The best three sat below 1e-4, where a uniform draw would put a quarter.
    let space = space();
    let history = history();

    let low = (0..60)
        .filter(|&trial| lr_of(&tpe(4).ask(&space, trial, &history).unwrap()) < 1e-4)
        .count();

    assert!(
        low > 40,
        "{low} of 60 below 1e-4, which is not concentrating"
    );
}

#[test]
fn it_prefers_the_option_the_good_trials_chose() {
    let space = space();
    let history = history();

    let adam = (0..60)
        .filter(|&trial| {
            tpe(4).ask(&space, trial, &history).unwrap().get("opt")
                == Some(&Setting::Choice("adam".into()))
        })
        .count();

    assert!(adam > 40, "{adam} of 60 chose adam");
}

#[test]
fn an_option_nobody_tried_stays_reachable() {
    // Unlikely rather than impossible: a search that cannot revisit cannot recover.
    let space = space();
    let history: Vec<(Point, Option<f64>)> = (0..8)
        .map(|i| (at(1e-4 * (i + 1) as f64, "adam"), Some(i as f64)))
        .collect();

    let sgd = (0..80)
        .filter(|&trial| {
            tpe(4).ask(&space, trial, &history).unwrap().get("opt")
                == Some(&Setting::Choice("sgd".into()))
        })
        .count();

    assert!(sgd > 0, "sgd became unreachable after nobody tried it");
}

#[test]
fn maximizing_looks_at_the_other_end_of_the_scores() {
    // The same history read as an accuracy: it goes to the big rates instead.
    let space = space();
    let history = history();
    let up = Tpe {
        goal: Goal::Maximize,
        ..tpe(4)
    };

    let high = (0..60)
        .filter(|&trial| lr_of(&up.ask(&space, trial, &history).unwrap()) > 1e-3)
        .count();

    assert!(high > 40, "{high} of 60 above 1e-3");
}

#[test]
fn a_trial_that_scored_nothing_comparable_is_dropped_and_not_counted_as_terrible() {
    let space = space();
    let clean = history();
    let mut history = clean.clone();
    history.push((at(2.0e-5, "adam"), Some(f64::NAN)));

    // The NaN sat among the good trials; dropped, the answer does not move.
    assert_eq!(
        tpe(4).ask(&space, 3, &history),
        tpe(4).ask(&space, 3, &clean),
    );
}

#[test]
fn the_same_seed_index_and_history_give_the_same_proposal() {
    let space = space();

    assert_eq!(
        tpe(4).ask(&space, 5, &history()),
        tpe(4).ask(&space, 5, &history())
    );
}

#[test]
fn everything_it_proposes_is_still_inside_the_knob() {
    // A bell near the edge lands outside: what falls off is pulled back on.
    let space = space();
    let history = history();

    for trial in 0..100 {
        let point = tpe(4).ask(&space, trial, &history).unwrap();
        assert!((1e-5..=1e-1).contains(&lr_of(&point)), "{point}");
    }
}

#[test]
fn what_is_in_flight_is_kept_away_from_and_does_not_vote_on_the_split() {
    // *Constant liar*, and the split is the half that is easy to get wrong: sized
    // over everything handed out, one more point promotes a trial into the good pile
    // and pulls the search **towards** the one in flight. Over what has a score, it cannot.
    let space = space();
    let scored: Vec<(Point, Option<f64>)> = vec![
        (at(9.0e-2, "adam"), Some(0.10)),
        (at(1.1e-5, "sgd"), Some(0.11)),
        (at(8.0e-2, "adam"), Some(0.12)),
        (at(1.3e-5, "sgd"), Some(0.13)),
        (at(5.0e-3, "adam"), Some(5.00)),
        (at(8.0e-3, "sgd"), Some(6.00)),
        (at(3.0e-3, "adam"), Some(7.00)),
        (at(2.0e-3, "sgd"), Some(8.00)),
    ];
    let mut warned = scored.clone();
    warned.push((at(8.5e-2, "adam"), None));

    let busy = |seen: &[(Point, Option<f64>)]| {
        (0..200)
            .filter(|&trial| {
                let point = tpe(4).ask(&space, trial, seen).unwrap();
                (lr_of(&point).ln() - 8.5e-2f64.ln()).abs() < 0.7
            })
            .count()
    };

    let (alone, told) = (busy(&scored), busy(&warned));
    assert!(
        told < alone,
        "being told somebody is at 8.5e-2 sent it there more, not less: \
         {alone} of 200 without, {told} with"
    );
}
