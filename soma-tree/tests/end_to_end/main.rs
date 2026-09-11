//! The binary, against a real repository, with a real interpreter.
//!
//! The one thing the other tests cannot check: that git, a worktree, Python and
//! the store still agree in one room. It skips without an interpreter.

use std::path::{Path, PathBuf};
use std::process::Command;

/// An interpreter that can import `somatize`, if there is one.
fn an_interpreter() -> Option<PathBuf> {
    let named = std::env::var_os("SOMA_TREE_PYTHON").map(PathBuf::from);
    let beside = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|at| at.join(".venv/bin/python"));
    named
        .into_iter()
        .chain(beside)
        .find(|python| imports_somatize(python))
}

fn imports_somatize(python: &Path) -> bool {
    Command::new(python)
        .args(["-c", "import somatize"])
        .output()
        .map(|said| said.status.success())
        .unwrap_or(false)
}

/// A base with `n` branches of two commits, an hour apart — commits in the same
/// second send `rev-list` back to traversing refs by name, which would lay
/// branches out alphabetically and look chronological.
fn a_fan_of(n: usize, python: &Path) -> tempfile::TempDir {
    let at = an_investigation(python);
    let git = |args: &[&str]| {
        let said = Command::new("git")
            .arg("-C")
            .arg(at.path())
            .args(args)
            .output()
            .expect("git runs");
        assert!(said.status.success(), "git {args:?}: {said:?}");
        String::from_utf8_lossy(&said.stdout).trim().to_string()
    };
    // Only a commit is stamped; `checkout` has nothing to do with a date.
    let commit = |said: &str, when: u64| {
        let done = Command::new("git")
            .arg("-C")
            .arg(at.path())
            .args(["commit", "-q", "-m", said])
            .env("GIT_AUTHOR_DATE", format!("{when} +0000"))
            .env("GIT_COMMITTER_DATE", format!("{when} +0000"))
            .output()
            .expect("git runs");
        assert!(done.status.success(), "committing `{said}`: {done:?}");
    };

    let base = git(&["rev-parse", "HEAD"]);
    for which in 1..=n as u64 {
        git(&["checkout", "-q", "-b", &format!("variant-{which}"), &base]);
        for step in 1..=2u64 {
            std::fs::write(at.path().join("variant.txt"), format!("{which}-{step}"))
                .expect("a file");
            git(&["add", "-A"]);
            commit(
                &format!("variant {which}, step {step}"),
                1_750_000_000 + which * 3600 + step * 600,
            );
        }
        git(&["checkout", "-q", &base]);
    }
    at
}

/// The example's repository, laid down in a temporary directory.
fn an_investigation(python: &Path) -> tempfile::TempDir {
    let at = tempfile::tempdir().expect("a temporary directory");
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/an-investigation.sh");
    let said = Command::new("bash")
        .arg(&script)
        .arg("--only-build")
        .arg(at.path())
        .env("SOMA_TREE_PYTHON", python)
        .output()
        .expect("bash runs");
    assert!(
        said.status.success(),
        "the example could not lay down its repository: {}",
        String::from_utf8_lossy(&said.stderr),
    );
    at
}

/// The interpreter, the repository and the one store, laid down once: per-test,
/// twenty-six tests probing four commits held twenty-six gigabytes of torch.
struct Laid {
    python: PathBuf,
    repo: tempfile::TempDir,
    remembering: tempfile::TempDir,
}

static LAID: std::sync::LazyLock<Option<Laid>> = std::sync::LazyLock::new(|| {
    let python = an_interpreter()?;
    let repo = an_investigation(&python);
    Some(Laid {
        python,
        repo,
        remembering: tempfile::tempdir().expect("a temporary directory"),
    })
});

/// The fan of branches, laid down once: what is expensive is probing, not building.
static FANNED: std::sync::LazyLock<Option<tempfile::TempDir>> = std::sync::LazyLock::new(|| {
    let laid = LAID.as_ref()?;
    Some(warmed(a_fan_of(3, &laid.python)))
});

/// Every commit probed before anybody fans out: cargo starts twenty tests at once,
/// so without this twenty find the store cold and all probe the same commits.
fn warmed(repo: tempfile::TempDir) -> tempfile::TempDir {
    warm(repo.path());
    repo
}

fn warm(repo: &Path) {
    let said = asking(repo, remembering(), &["log"]);
    assert!(
        said.status.code() != Some(2),
        "the store could not be warmed: {}",
        String::from_utf8_lossy(&said.stderr),
    );
}

/// Warmed on the way out: a `LazyLock` cannot be asked where the store is from
/// inside its own initialiser.
fn the_investigation() -> &'static Path {
    static WARM: std::sync::LazyLock<()> =
        std::sync::LazyLock::new(|| warm(LAID.as_ref().expect("an interpreter").repo.path()));
    std::sync::LazyLock::force(&WARM);
    LAID.as_ref().expect("an interpreter").repo.path()
}

fn the_fan() -> &'static Path {
    FANNED.as_ref().expect("an interpreter").path()
}

/// That repository in a directory of its own: a test lays out worktrees and writes
/// verdicts, both the repository's. The commits survive — git objects are named by
/// content — which is the half the shared store needs to hit.
fn a_copy_of(master: &Path) -> tempfile::TempDir {
    let at = tempfile::tempdir().expect("a temporary directory");
    let said = Command::new("cp")
        .arg("-a")
        .arg(format!("{}/.", master.display()))
        .arg(at.path())
        .output()
        .expect("cp runs");
    assert!(said.status.success(), "copying the fixture: {said:?}");
    at
}

/// What this copy calls its investigation, said with `--tree` and not by rewriting
/// the config: an edit there leaves a modified working tree, and `go` refuses to
/// move one of those — which is how this was found.
fn calls(at: &Path) -> String {
    at.file_name()
        .expect("a temporary directory has a name")
        .to_string_lossy()
        .into_owned()
}

/// The binary, in that repository, remembering there.
fn asking(at: &Path, remembering: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_somatize-tree"))
        .args(args)
        .arg("--repo")
        .arg(at)
        .arg("--tree")
        .arg(calls(at))
        .env("XDG_CACHE_HOME", remembering)
        .current_dir(at)
        .output()
        .expect("the binary runs")
}

/// The store every test shares.
fn remembering() -> &'static Path {
    LAID.as_ref()
        .expect("an interpreter, or the test would have returned")
        .remembering
        .path()
}

/// Runs the binary in that repository, and returns what it said.
fn somatize_tree(at: &Path, args: &[&str]) -> String {
    let said = asking(at, remembering(), args);
    assert!(
        said.status.code() != Some(2),
        "somatize-tree {args:?} could not run: {}",
        String::from_utf8_lossy(&said.stderr),
    );
    String::from_utf8_lossy(&said.stdout).into_owned()
}

/// The same, remembering where nobody else can see: the two tests about probing
/// assert what a first look costs, and a warmed store has no first look.
fn somatize_tree_alone(at: &Path, args: &[&str]) -> String {
    let said = asking(at, &at.join("cache"), args);
    assert!(
        said.status.code() != Some(2),
        "somatize-tree {args:?} could not run: {}",
        String::from_utf8_lossy(&said.stderr),
    );
    String::from_utf8_lossy(&said.stdout).into_owned()
}

/// What it said when it refused, which is stderr and not stdout.
fn soma_tree_refusing(at: &Path, args: &[&str]) -> String {
    let said = asking(at, remembering(), args);
    assert!(!said.status.success(), "a refusal was expected: {args:?}");
    String::from_utf8_lossy(&said.stderr).into_owned()
}

/// Every test needs the same two things, and skips for the same reason.
macro_rules! given {
    ($at:ident) => {
        let Some(laid) = LAID.as_ref() else {
            eprintln!("no interpreter that imports somatize: skipped");
            return;
        };
        let _ = laid;
        let $at = a_copy_of(the_investigation());
        let $at = $at.path();
    };
    // For the three that ask the interpreter directly, before the binary is near it.
    ($python:ident, $running:ident) => {
        let Some(laid) = LAID.as_ref() else {
            eprintln!("no interpreter that imports somatize: skipped");
            return;
        };
        let $python = laid.python.clone();
        let $running = ();
        let _ = $running;
    };
    // For the tests that copy their own shape and never run the interpreter.
    () => {
        if LAID.as_ref().is_none() {
            eprintln!("no interpreter that imports somatize: skipped");
            return;
        }
    };
}

#[test]
fn a_constructor_argument_moves_the_name_so_the_cache_misses() {
    given!(at);

    let said = somatize_tree(at, &["diff", "HEAD~3", "HEAD~2"]);

    assert!(said.contains("strict"), "{said}");
    assert!(said.contains("CHANGED"), "{said}");
    assert!(
        said.contains("Classify(threshold=1.0) → Classify(threshold=2.0)"),
        "it says what somebody typed, not two digests: {said}",
    );
    assert!(
        !said.contains("STALE"),
        "the name moved, so nothing stale is served: {said}",
    );
}

#[test]
fn the_body_of_a_forward_moves_no_name_and_the_cache_will_hit() {
    // The finding the tool exists for: soma says it on stderr during a run, this says
    // it before paying for one.
    given!(at);

    let said = somatize_tree(at, &["diff", "HEAD~2", "HEAD~1"]);

    assert!(said.contains("embed"), "{said}");
    assert!(said.contains("STALE"), "{said}");
    assert!(
        said.contains("the cache will HIT"),
        "and it says what that costs: {said}",
    );
}

#[test]
fn what_reads_a_stale_answer_is_suspect_even_though_nobody_edited_it() {
    given!(at);

    let said = somatize_tree(at, &["diff", "HEAD~2", "HEAD~1"]);

    assert!(said.contains("SUSPECT"), "{said}");
    for under in ["strict", "loose", "vote"] {
        assert!(said.contains(under), "`{under}` reads it too: {said}");
    }
}

#[test]
fn retraining_is_another_trial_and_not_another_variant() {
    // Weights are associated with a version rather than being one.
    given!(at);

    let said = somatize_tree(at, &["diff", "HEAD~1", "HEAD"]);

    assert!(said.contains("RESETTLED"), "{said}");
    assert!(
        said.contains("No node will be handed a cached value"),
        "nothing stale is served: {said}",
    );
    assert!(
        !said.contains("The edit is in"),
        "nobody edited anything: {said}",
    );
}

#[test]
fn a_walk_says_where_each_step_edited() {
    given!(at);

    let said = somatize_tree(at, &["log", "HEAD~3..HEAD"]);

    assert!(said.contains("edit: strict"), "{said}");
    assert!(said.contains("edit: embed"), "{said}");
    assert!(
        said.contains("no edit · resettled: embed"),
        "the retrain edited nothing, and it says which node was retrained: {said}",
    );
}

#[test]
fn a_walk_reaches_one_commit_past_its_range() {
    // `A..B` excludes `A`, so the oldest shown would have nothing to compare against.
    given!(at);

    let said = somatize_tree(at, &["log", "HEAD~3..HEAD"]);

    assert_eq!(said.matches('│').count(), 3, "{said}");
}

#[test]
fn a_verdict_is_written_down_and_shows_up_in_the_walk() {
    given!(at);
    somatize_tree(
        at,
        &["verdict", "invalid", "HEAD~2", "-m", "the loader lied"],
    );

    let said = somatize_tree(at, &["log", "HEAD~3..HEAD"]);

    assert!(said.contains("[invalid]"), "{said}");
}

#[test]
fn changing_your_mind_does_not_erase_what_you_thought_before() {
    // Why the journal is append-only: without `sound`, a mistaken `invalid` would
    // leave a whole subtree suspect for good.
    given!(at);
    somatize_tree(
        at,
        &["verdict", "invalid", "HEAD~2", "-m", "recall impossible"],
    );
    somatize_tree(
        at,
        &[
            "verdict",
            "sound",
            "HEAD~2",
            "-m",
            "it was the split I read",
        ],
    );

    let said = somatize_tree(at, &["show", "HEAD~2"]);

    assert!(said.contains("recall impossible"), "{said}");
    assert!(said.contains("it was the split I read"), "{said}");
    assert!(
        somatize_tree(at, &["log", "HEAD~3..HEAD"]).contains("[sound]"),
        "and the last word is the one that counts",
    );
}

#[test]
fn a_note_does_not_count_as_changing_your_mind() {
    given!(at);
    somatize_tree(at, &["verdict", "invalid", "HEAD~2", "-m", "no"]);
    somatize_tree(at, &["note", "HEAD~2", "-m", "recall was 0.61"]);

    assert!(
        somatize_tree(at, &["log", "HEAD~3..HEAD"]).contains("[invalid]"),
        "writing down what you saw is not a verdict",
    );
}

#[test]
fn doubt_reaches_a_commit_that_did_not_exist_when_it_was_cast() {
    // Why it is derived: a commit made afterwards is marked the moment it exists.
    given!(at);
    somatize_tree(
        at,
        &["verdict", "invalid", "HEAD~2", "-m", "the dataloader lied"],
    );

    let said = somatize_tree(at, &["log", "HEAD~3..HEAD"]);

    assert!(said.contains("[invalid]"), "{said}");
    assert_eq!(
        said.matches("[under something invalid]").count(),
        2,
        "the two commits under it, neither of them judged: {said}",
    );
}

#[test]
fn having_looked_and_found_nothing_does_not_put_numbers_in_doubt() {
    given!(at);
    somatize_tree(at, &["verdict", "sound", "HEAD~2", "-m", "checked it"]);

    let said = somatize_tree(at, &["log", "HEAD~3..HEAD"]);

    assert!(!said.contains("under something invalid"), "{said}");
}

#[test]
fn a_word_that_went_to_layer_2_says_where_it_went() {
    // What they need is not that they were wrong but where it is said now.
    given!(at);
    let said = soma_tree_refusing(at, &["verdict", "dead-end", "HEAD~2", "-m", "no way"]);

    assert!(said.contains("reasoning"), "{said}");
    assert!(said.contains("scope"), "{said}");
}

#[test]
fn asking_twice_gives_the_same_answer_and_touches_no_worktree() {
    // The second walk is a scan: disagreeing means the cache is keyed on too little,
    // which is exactly the mistake this tool reports about caches.
    given!(at);

    let once = somatize_tree_alone(at, &["log", "HEAD~3..HEAD"]);
    let twice = somatize_tree_alone(at, &["log", "HEAD~3..HEAD"]);

    assert_eq!(once, twice);
}

#[test]
fn no_worktree_is_left_behind() {
    // Git records a worktree in the repository and the next `add` on it refuses.
    given!(at);
    somatize_tree_alone(at, &["log", "HEAD~3..HEAD"]);

    let listed = Command::new("git")
        .arg("-C")
        .arg(at)
        .args(["worktree", "list"])
        .output()
        .expect("git runs");

    assert_eq!(
        String::from_utf8_lossy(&listed.stdout).lines().count(),
        1,
        "only the repository itself",
    );
}

#[test]
fn a_revspec_that_names_nothing_is_said_out_loud() {
    given!(at);

    let said = Command::new(env!("CARGO_BIN_EXE_somatize-tree"))
        .args(["diff", "no-such-thing", "HEAD", "--repo"])
        .arg(at)
        .env("XDG_CACHE_HOME", at.join("cache"))
        .output()
        .expect("the binary runs");

    assert_eq!(said.status.code(), Some(2), "trouble, not a difference");
    assert!(
        String::from_utf8_lossy(&said.stderr).contains("no-such-thing"),
        "and it says which one",
    );
}

#[test]
fn a_walk_with_nothing_typed_works_on_a_repository_of_any_length() {
    // A default of ten commits reaching past the root is an unknown-revision error:
    // a default nobody typed has to work on the repository they have.
    given!(at);

    let said = somatize_tree(at, &["log"]);

    assert!(said.contains("4 commits"), "{said}");
    assert!(!said.contains("unknown revision"), "{said}");
}

#[test]
fn a_range_somebody_did_type_is_still_taken_at_their_word() {
    // Being told the range names nothing beats four commits nobody asked for.
    given!(at);

    let said = Command::new(env!("CARGO_BIN_EXE_somatize-tree"))
        .args(["log", "HEAD~40..HEAD", "--repo"])
        .arg(at)
        .env("XDG_CACHE_HOME", at.join("cache"))
        .output()
        .expect("the binary runs");

    assert_eq!(said.status.code(), Some(2), "trouble, not a short walk");
}

#[test]
fn every_branch_is_walked_and_not_only_the_one_checked_out() {
    // A sibling is not an ancestor: a walk from one tip sees no other variant.
    given!();
    let at = a_copy_of(the_fan());
    let at = at.path();

    let said = somatize_tree(at, &["log"]);

    for which in 1..=3 {
        assert!(said.contains(&format!("variant {which}, step 2")), "{said}");
    }
}

#[test]
fn a_step_comes_from_a_parent_and_not_from_the_line_above_it() {
    // Adjacent entries are three lines of exploration: pairing them would answer
    // confidently about an edit nobody made.
    given!();
    let at = a_copy_of(the_fan());
    let at = at.path();

    let walk: serde_json::Value =
        serde_json::from_str(&somatize_tree(at, &["log", "--json"])).expect("json");
    let steps = walk["steps"].as_array().expect("steps");

    // Where the branches were cut has three steps out; a walk pairing adjacent
    // entries would give every commit exactly one.
    let mut out: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for step in steps {
        *out.entry(step["from"].as_str().expect("a hash"))
            .or_default() += 1;
    }
    let fan = out.values().copied().max().unwrap_or(0);

    assert_eq!(
        fan, 3,
        "one step out per variant, off the commit they were cut from"
    );
}

#[test]
fn doubt_goes_down_a_branch_and_not_across_to_its_siblings() {
    // Doubt was worked out against *a* tip, usually on somebody else's branch, so a
    // verdict cast on one variant reached nothing.
    given!();
    let at = a_copy_of(the_fan());
    let at = at.path();
    somatize_tree(
        at,
        &["verdict", "invalid", "variant-2~1", "-m", "the split lied"],
    );

    let walk: serde_json::Value =
        serde_json::from_str(&somatize_tree(at, &["log", "--json"])).expect("json");
    let doubted: Vec<&str> = walk["stops"]
        .as_array()
        .expect("stops")
        .iter()
        .filter(|stop| stop["doubted"] == serde_json::json!(true))
        .map(|stop| stop["subject"].as_str().unwrap_or_default())
        .collect();

    assert!(
        doubted
            .iter()
            .any(|said| said.contains("variant 2, step 2")),
        "it reaches the commit under it: {doubted:?}",
    );
    assert!(
        !doubted
            .iter()
            .any(|said| said.contains("variant 1") || said.contains("variant 3")),
        "and nothing on anybody else's branch: {doubted:?}",
    );
}

#[test]
fn an_edit_that_does_not_parse_is_caught_before_anything_else_runs() {
    // The cheapest question first: importing to find a typo costs an interpreter and a torch.
    given!(python, running);
    let at = a_copy_of(the_investigation());

    let said = Command::new(&python)
        .arg(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/soma_tree_probe.py"))
        .args(["--build", "experiments.encoder:build", "--check", "embed"])
        .current_dir(at.path())
        .output()
        .expect("the probe runs");
    let answer: serde_json::Value =
        serde_json::from_slice(&said.stdout).expect("the probe writes json");
    let checks = answer["checks"].as_array().expect("checks");

    assert_eq!(checks[0]["what"], "syntax");
    assert_eq!(checks[0]["ok"], true, "the example's own code parses");
}

#[test]
fn the_graph_still_building_is_its_own_question() {
    // What a linter cannot see: it parses, lints clean, and nobody can run it.
    given!(python, running);
    let at = a_copy_of(the_investigation());
    let file = at.path().join("experiments/encoder.py");
    let was = std::fs::read_to_string(&file).expect("the module");
    std::fs::write(&file, was.replace("class Embed(", "class Embedding(")).expect("an edit");

    let said = Command::new(&python)
        .arg(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/soma_tree_probe.py"))
        .args(["--build", "experiments.encoder:build", "--check", "embed"])
        .current_dir(at.path())
        .output()
        .expect("the probe runs");
    let answer: serde_json::Value =
        serde_json::from_slice(&said.stdout).expect("the probe writes json");
    let checks = answer["checks"].as_array().expect("checks");

    assert!(
        checks
            .iter()
            .any(|one| one["what"] == "syntax" && one["ok"] == true),
        "it parses: {checks:?}",
    );
    assert!(
        checks
            .iter()
            .any(|one| one["what"] == "the graph builds" && one["ok"] == false),
        "and it does not build: {checks:?}",
    );
}

#[test]
fn running_on_real_data_says_so_rather_than_inventing_some() {
    // A green light from a fabricated value would say an edit was safe on data that
    // never existed.
    given!(python, running);
    let at = a_copy_of(the_investigation());

    let said = Command::new(&python)
        .arg(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/soma_tree_probe.py"))
        .args(["--build", "experiments.encoder:build", "--check", "embed"])
        .current_dir(at.path())
        .output()
        .expect("the probe runs");
    let answer: serde_json::Value =
        serde_json::from_slice(&said.stdout).expect("the probe writes json");

    let run = answer["checks"]
        .as_array()
        .expect("checks")
        .iter()
        .find(|one| one["what"] == "it runs on real data")
        .expect("it was asked");

    assert_eq!(run["skipped"], true, "skipped, not passed: {run}");
}

#[test]
fn a_version_with_no_trials_says_where_they_are_written() {
    // *0 trials* would read as "written from here"; soma writes them from the machine
    // running the study, under this name.
    given!(at);

    let said = somatize_tree(at, &["trials", "HEAD"]);

    assert!(said.contains("0 trials"), "{said}");
    assert!(said.contains("somatize"), "{said}");
    assert!(said.contains("study="), "{said}");
}

#[test]
fn the_name_of_a_versions_study_comes_from_the_commit() {
    // The whole coupling with soma is this name, and it has to be copyable from here.
    given!(at);
    let commit = String::from_utf8_lossy(
        &Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(at)
            .output()
            .expect("git")
            .stdout,
    )
    .trim()
    .to_string();

    let said = somatize_tree(at, &["trials", "HEAD"]);

    assert!(said.contains(&format!("/{commit}")), "{said}");
}

#[test]
fn a_goal_that_says_no_direction_is_refused_rather_than_ignored() {
    // A typo in `goal` would stop saying which was best and not say why.
    given!(at);
    std::fs::write(
        at.join("soma-tree.toml"),
        "build = \"experiments.encoder:build\"\ngoal = \"mas\"\n",
    )
    .expect("the config");

    let said = soma_tree_refusing(at, &["trials", "HEAD"]);

    assert!(said.contains("min"), "{said}");
    assert!(said.contains("max"), "{said}");
}

/// Abandons a commit's line the way the view writes it: an attempt citing it, and
/// a decision scoped to that attempt.
fn abandoned(at: &Path, commit: &str) {
    let kept = somatize_store::Local::at(at.join("store")).expect("a store");
    // The binary's name and not the config's: another one leaves the moves unread,
    // with no error.
    let moves = somatize_tree::moves::Moves::of(calls(at), &kept);
    let a = moves
        .add(somatize_tree::moves::Writing {
            cites: vec![somatize_tree::moves::Cited {
                what: "commit".into(),
                id: commit.into(),
            }],
            ..somatize_tree::moves::Writing::new(
                somatize_tree::moves::Kind::Attempt,
                "this-way",
                "this way",
                "me",
            )
        })
        .expect("the attempt");
    moves
        .add(somatize_tree::moves::Writing {
            scope: somatize_tree::moves::Scope::of(vec![a]),
            course: Some(somatize_tree::moves::Course::Abandon),
            ..somatize_tree::moves::Writing::new(
                somatize_tree::moves::Kind::Decision,
                "nowhere",
                "it leads nowhere",
                "me",
            )
        })
        .expect("the decision");
}

#[test]
fn an_abandoned_line_folds_and_says_how_many_it_hides() {
    given!(at);
    let commit = revision(at, "HEAD~2");
    abandoned(at, &commit);

    let said = somatize_tree(at, &["log", "--store", &store(at), "HEAD~3..HEAD"]);

    // Named in the step it came out of: a hash pointing at an undrawn row is a dead end.
    assert!(
        !said.contains(&format!("{}  ", &commit[..12])),
        "folded: {said}"
    );
    assert!(
        said.contains("(pruned)"),
        "and said, not left dangling: {said}"
    );
    // Never in silence: the missing row is counted out loud.
    assert!(said.contains("pruned lines"), "{said}");
    assert!(said.contains("--all-lines"), "{said}");
}

#[test]
fn nothing_is_deleted_by_pruning() {
    // A line that did not work is the most reusable thing an investigation produces.
    given!(at);
    let commit = revision(at, "HEAD~2");
    abandoned(at, &commit);

    let said = somatize_tree(
        at,
        &["log", "--all-lines", "--store", &store(at), "HEAD~3..HEAD"],
    );

    assert!(said.contains(&commit[..12]), "{said}");
    assert!(
        said.contains("abandon"),
        "and it says why it was not drawn: {said}"
    );
}

#[test]
fn whoever_processes_the_answer_gets_all_of_it() {
    // Folding is for readability: hiding it from the JSON would really hide it.
    given!(at);
    let commit = revision(at, "HEAD~2");
    abandoned(at, &commit);

    let said = somatize_tree(
        at,
        &["log", "--json", "--store", &store(at), "HEAD~3..HEAD"],
    );

    assert!(said.contains(&commit), "{said}");
    assert!(
        said.contains("\"pruned\": true"),
        "and said, not hidden: {said}"
    );
}

#[test]
fn a_commit_judged_wrong_does_not_fold_even_on_an_abandoned_line() {
    // An `invalid` doubts the measurement the decision leaned on: hiding it hides
    // the very reason to look again.
    given!(at);
    let commit = revision(at, "HEAD~2");
    abandoned(at, &commit);
    somatize_tree(
        at,
        &[
            "verdict",
            "invalid",
            "--store",
            &store(at),
            &commit,
            "-m",
            "the split was lying",
        ],
    );

    let said = somatize_tree(at, &["log", "--store", &store(at), "HEAD~3..HEAD"]);

    assert!(said.contains(&commit[..12]), "{said}");
}

/// The whole sha of a revspec, so it can be looked for in an output.
fn revision(at: &Path, rev: &str) -> String {
    String::from_utf8_lossy(
        &Command::new("git")
            .args(["rev-parse", rev])
            .current_dir(at)
            .output()
            .expect("git")
            .stdout,
    )
    .trim()
    .to_string()
}

fn store(at: &Path) -> String {
    at.join("store").to_string_lossy().into_owned()
}

#[test]
fn a_repository_with_nothing_to_build_reads_the_same() {
    // Work from before soma has reasoning worth reading and no graph to probe;
    // requiring `build` tied layer 2 to layer 1 by configuration, not by facts.
    given!(at);
    std::fs::write(at.join("soma-tree.toml"), "tree = \"terminada\"\n").expect("the config");

    let said = somatize_tree(at, &["log", "--store", &store(at), "HEAD~3..HEAD"]);

    assert!(
        said.contains("no probe"),
        "and said, not left blank: {said}"
    );
    assert!(
        said.matches("\n").count() > 3,
        "the stops are still there: {said}"
    );
    // The missing half says so: `restless` counts steps and a walk with no probe has
    // none, so the reassuring sentence was said about work nobody had looked at.
    assert!(
        said.contains("Nothing here was compared"),
        "and no step is called comparable when none was taken: {said}",
    );
    assert!(
        !said.contains("No step leaves"),
        "which is the sentence this must never say by accident: {said}",
    );
}

#[test]
fn and_what_does_need_a_probe_says_that_it_is_missing() {
    given!(at);
    std::fs::write(at.join("soma-tree.toml"), "tree = \"terminada\"\n").expect("the config");

    let said = soma_tree_refusing(at, &["diff", "HEAD~1", "HEAD", "--store", &store(at)]);

    assert!(said.contains("build"), "{said}");
    assert!(
        said.contains("reasoning"),
        "and where it can be read: {said}"
    );
}

/// A network across three modules assembled in an `__init__`, which the example's
/// fixture does not have: there `code` and `reaches` say the same thing.
fn spread_across_files() -> tempfile::TempDir {
    let at = tempfile::tempdir().expect("a temporary directory");
    let net = at.path().join("experiments");
    std::fs::create_dir_all(&net).expect("a package");
    std::fs::write(
        net.join("parts.py"),
        "WIDTH = 32\n\n\nclass Router:\n    def route(self, x):\n        return x[:WIDTH]\n",
    )
    .expect("a file");
    std::fs::write(
        net.join("head.py"),
        "from experiments.parts import Router\n\n\nclass Head:\n    def __init__(self):\n        \
         self.router = Router()\n\n    def run(self, x):\n        return self.router.route(x)\n",
    )
    .expect("a file");
    std::fs::write(
        net.join("encoder.py"),
        "from somatize import Graph, Node\n\nfrom experiments.head import Head\n\n\n\
         class Encoder(Node):\n    def __init__(self):\n        self.net = Head()\n\n    \
         def forward(self, x, ctx):\n        return self.net.run(x)\n\n\n\
         def build():\n    return Graph.somatize(Encoder().named(\"encoder\"))\n",
    )
    .expect("a file");
    at
}

fn probed_reaches(python: &Path, at: &Path) -> serde_json::Value {
    let said = Command::new(python)
        .arg(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/soma_tree_probe.py"))
        .args(["--build", "experiments.encoder:build", "--commit", "HEAD"])
        .current_dir(at)
        .output()
        .expect("the probe runs");
    assert!(
        said.status.success(),
        "the probe refused: {}",
        String::from_utf8_lossy(&said.stderr)
    );
    let answer: serde_json::Value =
        serde_json::from_slice(&said.stdout).expect("the probe writes json");
    answer["reaches"].clone()
}

#[test]
fn a_node_says_every_file_its_network_is_written_across() {
    // A node *is* its class, so `getsourcefile` knows one of three files and the
    // other two were nowhere in the answer, though inside the fingerprint all along.
    given!(python, running);
    let at = spread_across_files();

    let reaches = probed_reaches(&python, at.path());
    let files: Vec<&str> = reaches["encoder"]["files"]
        .as_array()
        .expect("the files")
        .iter()
        .map(|one| one["file"].as_str().expect("a path"))
        .collect();

    assert_eq!(
        files,
        [
            "experiments/encoder.py",
            "experiments/head.py",
            "experiments/parts.py"
        ],
        "all three, and relative to the checkout",
    );
}

#[test]
fn each_file_says_which_definitions_of_it_the_node_reaches() {
    // The whole file is shown because it is what gets edited, and which class arrived
    // is said, or the box keeps quiet about the half that matters.
    given!(python, running);
    let at = spread_across_files();

    let reaches = probed_reaches(&python, at.path());
    let of = |file: &str| -> Vec<String> {
        reaches["encoder"]["files"]
            .as_array()
            .expect("the files")
            .iter()
            .find(|one| one["file"] == file)
            .unwrap_or_else(|| panic!("`{file}` is not there"))["defs"]
            .as_array()
            .expect("the definitions")
            .iter()
            .map(|one| one["called"].as_str().expect("a name").to_string())
            .collect()
    };

    assert_eq!(of("experiments/parts.py"), ["Router"]);
    assert_eq!(of("experiments/head.py"), ["Head"]);
    assert_eq!(of("experiments/encoder.py"), ["Encoder"]);
}

#[test]
fn a_file_that_stops_being_reached_leaves_the_answer() {
    // The closure the fingerprint already walked, so it stops naming a file exactly
    // when it stops being in the version.
    given!(python, running);
    let at = spread_across_files();
    let head = at.path().join("experiments/head.py");
    std::fs::write(
        &head,
        "class Head:\n    def run(self, x):\n        return x\n",
    )
    .expect("an edit");

    let reaches = probed_reaches(&python, at.path());
    let files: Vec<&str> = reaches["encoder"]["files"]
        .as_array()
        .expect("the files")
        .iter()
        .map(|one| one["file"].as_str().expect("a path"))
        .collect();

    assert!(
        !files.contains(&"experiments/parts.py"),
        "nobody reaches `parts.py` any more: {files:?}",
    );
}

#[test]
fn a_move_is_written_from_the_terminal_and_found_again_by_its_name() {
    // The gap the original left: reasoning could only be written from the browser.
    given!(at);

    somatize_tree(at, &["ask", "capacity", "-m", "does more capacity help?"]);
    somatize_tree(
        at,
        &[
            "tried",
            "quadratic",
            "-m",
            "the embedding becomes quadratic",
            "--under",
            "capacity",
            "--cites",
            "HEAD~1",
        ],
    );

    let said = somatize_tree(at, &["here", "HEAD~1"]);

    assert!(said.contains("quadratic"), "{said}");
    assert!(said.contains("attempt"), "{said}");
}

#[test]
fn a_commit_nobody_wrote_a_reason_for_says_that_rather_than_nothing() {
    // Not the same as there being no reason, which is the point of asking.
    given!(at);

    let said = somatize_tree(at, &["here", "HEAD"]);

    assert!(
        said.contains("nobody has written down"),
        "silence would read as there being no reason: {said}",
    );
}

#[test]
fn going_to_a_move_lands_on_the_commit_it_ran_on_a_branch_of_its_own() {
    given!(at);
    somatize_tree(at, &["ask", "capacity", "-m", "does more capacity help?"]);
    somatize_tree(
        at,
        &[
            "tried",
            "quadratic",
            "-m",
            "this way",
            "--under",
            "capacity",
            "--cites",
            "HEAD~1",
        ],
    );
    let meant = Command::new("git")
        .arg("-C")
        .arg(at)
        .args(["rev-parse", "--short=12", "HEAD~1"])
        .output()
        .expect("git runs");
    let meant = String::from_utf8_lossy(&meant.stdout).trim().to_string();

    somatize_tree(at, &["go", "quadratic"]);

    let branch = Command::new("git")
        .arg("-C")
        .arg(at)
        .args(["branch", "--show-current"])
        .output()
        .expect("git runs");
    assert_eq!(
        String::from_utf8_lossy(&branch.stdout).trim(),
        "quadratic",
        "a branch of its own",
    );
    let head = Command::new("git")
        .arg("-C")
        .arg(at)
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .expect("git runs");
    assert_eq!(
        String::from_utf8_lossy(&head.stdout).trim(),
        meant,
        "and on the commit that attempt cited",
    );
}

#[test]
fn going_twice_refuses_rather_than_joining_a_line_somebody_is_on() {
    // Arriving is arriving to make the next variant. The refusal asks git whether the
    // ref resolves rather than reading a message in the caller's language.
    given!(at);
    somatize_tree(
        at,
        &["tried", "quadratic", "-m", "this way", "--cites", "HEAD~1"],
    );
    somatize_tree(at, &["go", "quadratic"]);

    let said = soma_tree_refusing(at, &["go", "quadratic"]);

    assert!(said.contains("already a branch"), "{said}");
    assert!(said.contains("--branch"), "and says the way out: {said}");
}

#[test]
fn a_move_that_ran_nothing_cannot_be_visited_and_says_why() {
    given!(at);
    somatize_tree(at, &["ask", "capacity", "-m", "does more capacity help?"]);

    let said = soma_tree_refusing(at, &["go", "capacity"]);

    assert!(said.contains("cites no commit"), "{said}");
}

#[test]
fn going_with_uncommitted_work_refuses_rather_than_carrying_it_along() {
    given!(at);
    somatize_tree(
        at,
        &["tried", "quadratic", "-m", "this way", "--cites", "HEAD~1"],
    );
    std::fs::write(at.join("experiments/encoder.py"), "# half written\n").expect("a file");

    let said = soma_tree_refusing(at, &["go", "quadratic"]);

    assert!(said.contains("not committed"), "{said}");
    assert!(said.contains("encoder.py"), "and which work: {said}");
}

#[test]
fn two_moves_cannot_answer_to_one_name_from_the_terminal_either() {
    given!(at);
    somatize_tree(at, &["ask", "capacity", "-m", "does more capacity help?"]);

    let said = soma_tree_refusing(at, &["ask", "capacity", "-m", "asked twice"]);

    assert!(said.contains("already names"), "{said}");
}

#[test]
fn a_parent_nobody_knows_writes_nothing_and_leaves_the_name_free() {
    // Hanging after the write let a mistyped `--under` claim the name, store a move
    // rooted nowhere and refuse — leaving the command untypeable. Two assertions:
    // nothing was kept, and the name is still free.
    given!(at);
    somatize_tree(at, &["ask", "capacity", "-m", "does more capacity help?"]);

    let said = soma_tree_refusing(
        at,
        &[
            "suppose",
            "wider",
            "-m",
            "width is the bottleneck",
            "--under",
            "capacitty",
        ],
    );
    assert!(said.contains("capacitty"), "and which name: {said}");

    let outlined = somatize_tree(at, &["moves"]);
    assert!(
        !outlined.contains("wider"),
        "a refused move is not half-written: {outlined}",
    );

    // The same command, spelled right, and it goes where it was meant to.
    somatize_tree(
        at,
        &[
            "suppose",
            "wider",
            "-m",
            "width is the bottleneck",
            "--under",
            "capacity",
        ],
    );
    assert!(
        somatize_tree(at, &["moves"]).contains("  wider · hypothesis"),
        "and hangs where it was told the second time",
    );
}

#[test]
fn what_was_just_written_down_can_be_read_from_the_same_place() {
    // Nine verbs that write and no way to see the result without citing a commit.
    given!(at);

    somatize_tree(at, &["ask", "capacity", "-m", "does more capacity help?"]);
    somatize_tree(
        at,
        &[
            "suppose",
            "wider",
            "-m",
            "width is the bottleneck",
            "--under",
            "capacity",
        ],
    );
    somatize_tree(at, &["ask", "loose-end", "-m", "and the checkpoint?"]);

    let said = somatize_tree(at, &["moves"]);
    let lines: Vec<&str> = said.lines().collect();

    assert!(lines[0].starts_with("capacity · question · open"), "{said}");
    assert!(
        lines[1].starts_with("  wider · hypothesis · open"),
        "{said}"
    );
    // Work waiting for a place is a root of its own, not something missing.
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("loose-end · question")),
        "{said}",
    );
}

#[test]
fn an_outline_folds_what_somebody_abandoned_and_says_how_many_and_why() {
    given!(at);

    somatize_tree(at, &["ask", "capacity", "-m", "does more capacity help?"]);
    somatize_tree(
        at,
        &[
            "tried",
            "four-x",
            "-m",
            "four times the width",
            "--under",
            "capacity",
        ],
    );
    somatize_tree(
        at,
        &[
            "decide",
            "abandon",
            "drop-4x",
            "-m",
            "it will not fit",
            "--about",
            "four-x",
        ],
    );

    let folded = somatize_tree(at, &["moves"]);
    assert!(
        folded.contains("⋯ 1 folded · abandon · it will not fit"),
        "{folded}"
    );
    assert!(!folded.contains("drop-4x"), "{folded}");

    // Nothing is deleted: a line that did not work is the most reusable thing here.
    let all = somatize_tree(at, &["moves", "--all-lines"]);
    assert!(all.contains("drop-4x"), "{all}");
}

#[test]
fn a_reasoning_reads_the_same_from_the_terminal_and_as_data() {
    // A second copy of this derivation in the drawer would quietly disagree.
    given!(at);
    somatize_tree(at, &["ask", "capacity", "-m", "does more capacity help?"]);

    let said: serde_json::Value =
        serde_json::from_str(&somatize_tree(at, &["moves", "--json"])).expect("json");

    assert_eq!(said["moves"][0]["name"], "capacity");
    assert_eq!(said["moves"][0]["standing"], "open");
    assert_eq!(said["moves"][0]["pruned"], false);
}

#[test]
fn going_back_restores_both_halves_of_what_ran() {
    // A commit says what the code was, not what ran: landing on it without the
    // invocation is landing on half of it.
    given!(at);
    let ran = "sha256:0000";
    somatize_tree(
        at,
        &[
            "tried",
            "decorr-0.1",
            "-m",
            "the decorrelation weight at 0.1",
            "--cites",
            "HEAD~1",
            "--ran",
            ran,
        ],
    );

    let said = somatize_tree(at, &["go", "decorr-0.1"]);

    assert!(said.contains("ran with"), "{said}");
    // Named even when this store lacks it: a blank reads as carrying no configuration.
    assert!(said.contains(ran), "{said}");
}

#[test]
fn an_invocation_is_kept_from_the_terminal_and_cited_by_what_it_names() {
    // Without this, `tried --ran` asked for a digest with nowhere to get one.
    given!(at);

    let file = at.join("invocation.txt");
    std::fs::write(&file, "run.py --decorr-weight 0.1\n").expect("a file");

    let digest = somatize_tree(at, &["keep", &file.display().to_string()])
        .trim()
        .to_string();
    somatize_tree(
        at,
        &[
            "tried",
            "decorr-0.1",
            "-m",
            "at 0.1",
            "--cites",
            "HEAD~1",
            "--ran",
            &digest,
        ],
    );

    let said = somatize_tree(at, &["go", "decorr-0.1"]);
    assert!(said.contains("--decorr-weight 0.1"), "{said}");
}

#[test]
fn show_says_what_a_commit_was_for_and_not_only_what_was_written_about_it() {
    // They disagreed: `here` listed attempts citing a commit, `show` said nobody had.
    given!(at);
    somatize_tree(
        at,
        &["tried", "quadratic", "-m", "this way", "--cites", "HEAD~1"],
    );

    let said = somatize_tree(at, &["show", "HEAD~1"]);

    assert!(said.contains("quadratic"), "{said}");
    assert!(
        !said.contains("Nobody has said anything"),
        "one attempt cites it: {said}",
    );
}
