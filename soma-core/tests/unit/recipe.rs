//! What a node's output will be called, with nothing executed.
//!
//! The other half of the same promise lives in `execution`: what a run keeps
//! is kept under the name that was foreseen for it.

use crate::doubles::{Add, Mean, Notebook, Panics};
use somatize_core::{
    Cached, Checked, Executor, Graph, Key, Keys, NodeId, Plan, Recipe, Value, node,
};

/// A chain of three, all named by `somatize`, the middle one kept.
fn a_chain_kept_in_the_middle(salt: Option<&str>) -> Graph<Checked> {
    let mut g = (node("a", Add(1.0)) >> node("b", Add(10.0)) >> node("c", Add(100.0)))
        .checked()
        .unwrap();
    g.entry_mut(&NodeId::from("b")).unwrap().cached = Some(Cached {
        salt: salt.map(str::to_string),
    });
    g
}

/// The one name of a node that maps nothing.
fn only_name(named: &std::collections::HashMap<NodeId, Keys>, id: &str) -> Key {
    match named.get(&NodeId::from(id)) {
        Some(Keys::One(key)) => key.clone(),
        other => panic!("`{id}` should have had one name, and had {other:?}"),
    }
}

#[test]
fn the_names_foreseen_are_the_names_things_are_kept_under() {
    // What the cold pass says a node will be called is what the run calls it.
    let g = a_chain_kept_in_the_middle(None);
    let plan = Plan::of(&g).unwrap();
    let notebook = Notebook::new();
    let (named, _) = Recipe::over(&g, &notebook).foreseen(&plan, &Value::number(0.0));
    Executor::new(&g)
        .keeping(&notebook)
        .run(&plan, Value::number(0.0))
        .unwrap();

    assert_eq!(notebook.names(), vec![only_name(&named, "b")]);
}

#[test]
fn nothing_ran_to_find_out() {
    // The recipe is enough, so it can be asked of a graph nobody can execute here.
    let mut g = (node("a", Add(1.0)) >> node("b", Panics))
        .checked()
        .unwrap();
    g.entry_mut(&NodeId::from("b")).unwrap().cached = Some(Cached::default());
    let plan = Plan::of(&g).unwrap();
    let notebook = Notebook::new();

    let (named, _) = Recipe::over(&g, &notebook).foreseen(&plan, &Value::number(0.0));

    assert_eq!(named.len(), 2, "both were named and neither was asked");
}

#[test]
fn a_changed_recipe_renames_what_is_under_it_and_nothing_above() {
    // A salt reaches every name below and none above, which is the asymmetry that
    // tells an edit that invalidated an encoder from one that touched the head.
    let plain = a_chain_kept_in_the_middle(None);
    let salted = a_chain_kept_in_the_middle(Some("a100-fp16"));
    let plan = Plan::of(&plain).unwrap();
    let notebook = Notebook::new();
    let names = |g: &Graph<Checked>| {
        Recipe::over(g, &notebook)
            .foreseen(&plan, &Value::number(0.0))
            .0
    };

    let (before, after) = (names(&plain), names(&salted));

    assert_eq!(
        only_name(&before, "a"),
        only_name(&after, "a"),
        "what is above the change keeps its name, and so its kept answer",
    );
    assert_ne!(only_name(&before, "b"), only_name(&after, "b"));
    assert_ne!(
        only_name(&before, "c"),
        only_name(&after, "c"),
        "a name is made of names, so the change reaches everything under it",
    );
}

#[test]
fn what_cannot_be_foreseen_is_missing_rather_than_wrong() {
    // A mapped node is named by items nobody has yet; reading that as "unchanged" costs a week.
    let g = (node("a", Add(1.0)).mapped() >> node("b", Mean))
        .checked()
        .unwrap();
    let plan = Plan::of(&g).unwrap();
    let notebook = Notebook::new();

    let (named, _) =
        Recipe::over(&g, &notebook).foreseen(&plan, &Value::list(vec![Value::number(1.0)]));

    assert!(!named.contains_key(&NodeId::from("a")));
    assert!(!named.contains_key(&NodeId::from("b")));
}

#[test]
fn what_a_node_was_built_with_is_in_its_name() {
    // The other half of what implements a node: `Embed(512)` and `Embed(64)` are two answers.
    let g = a_chain_kept_in_the_middle(None);
    let plan = Plan::of(&g).unwrap();
    let notebook = Notebook::new();
    let names = |g: &Graph<Checked>| {
        Recipe::over(g, &notebook)
            .foreseen(&plan, &Value::number(0.0))
            .0
    };
    let mut built = g.clone();
    built.entry_mut(&NodeId::from("b")).unwrap().declaration = Some("Embed(dim=64)".into());

    let (plain, other) = (names(&g), names(&built));

    assert_eq!(only_name(&plain, "a"), only_name(&other, "a"));
    assert_ne!(only_name(&plain, "b"), only_name(&other, "b"));
    assert_ne!(
        only_name(&plain, "c"),
        only_name(&other, "c"),
        "a name is made of names, so it reaches everything under it",
    );
}

#[test]
fn and_nobody_saying_what_built_it_is_not_a_reason_to_refuse_a_name() {
    // Refusing is `cacheable`'s side of it; here there is still a name.
    let g = a_chain_kept_in_the_middle(None);
    let plan = Plan::of(&g).unwrap();
    let notebook = Notebook::new();

    let (named, _) = Recipe::over(&g, &notebook).foreseen(&plan, &Value::number(0.0));

    assert_eq!(named.len(), 3);
}
