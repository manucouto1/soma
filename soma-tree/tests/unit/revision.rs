//! Reading a repository, against a real one built for the occasion.
//!
//! `git` and not a double: what is checked is that the arguments mean what they
//! are believed to, and a double would agree with the belief.

use somatize_tree::revision::{ALL, beneath, commits_in, parent_of};
use std::path::Path;
use std::process::Command;

/// A repository with `n` commits on top of a first one, oldest called `base`.
fn a_line_of(n: usize) -> tempfile::TempDir {
    let at = tempfile::tempdir().expect("a temporary directory");
    let run = |args: &[&str]| {
        let said = Command::new("git")
            .arg("-C")
            .arg(at.path())
            .args(args)
            .output()
            .expect("git runs");
        assert!(said.status.success(), "git {args:?}: {said:?}");
    };
    run(&["init", "-q"]);
    run(&["config", "user.email", "t@t"]);
    run(&["config", "user.name", "t"]);
    for which in 0..=n {
        std::fs::write(at.path().join("a.txt"), format!("{which}")).expect("a file");
        run(&["add", "-A"]);
        run(&[
            "commit",
            "-q",
            "-m",
            &match which {
                0 => "base".to_string(),
                _ => format!("step {which}"),
            },
        ]);
    }
    at
}

fn subjects(repo: &Path, commits: &[String]) -> Vec<String> {
    let told = somatize_tree::revision::told(repo, commits);
    commits
        .iter()
        .map(|commit| told[commit].1.clone())
        .collect()
}

#[test]
fn a_range_comes_back_newest_first() {
    let at = a_line_of(3);

    let commits = commits_in(at.path(), "HEAD~3..HEAD", 10).expect("a range");

    assert_eq!(
        subjects(at.path(), &commits),
        ["step 3", "step 2", "step 1"]
    );
}

#[test]
fn a_range_leaves_out_where_it_starts_which_is_why_the_parent_is_asked_for() {
    // `A..B` excludes `A`, so the oldest row has nothing under it until `parent_of`
    // reaches past the range — the same reach `git log -p` makes.
    let at = a_line_of(3);
    let commits = commits_in(at.path(), "HEAD~3..HEAD", 10).expect("a range");

    let under = parent_of(at.path(), commits.last().expect("three of them"));

    assert_eq!(
        subjects(at.path(), &[under.expect("step 1 has a parent")])[0],
        "base",
    );
}

#[test]
fn the_first_commit_of_all_has_nothing_under_it() {
    // Not an error: a walk reaching the root prints a row with no step.
    let at = a_line_of(0);
    let commits = commits_in(at.path(), "HEAD", 10).expect("one commit");

    assert_eq!(parent_of(at.path(), &commits[0]), None);
}

#[test]
fn a_revspec_that_is_not_one_is_said_so_and_not_guessed_at() {
    let at = a_line_of(1);

    assert!(commits_in(at.path(), "no-such-branch..HEAD", 10).is_err());
}

#[test]
fn asking_for_more_than_there_are_is_an_answer_and_not_an_error() {
    // `HEAD~10..HEAD` on four commits is *unknown revision*, not an empty walk, so
    // a default nobody typed cannot be a range.
    let at = a_line_of(3);

    let commits = commits_in(at.path(), "HEAD", 10).expect("as many as there are");

    assert_eq!(
        commits.len(),
        4,
        "everything, and no complaint about the rest"
    );
}

#[test]
fn and_a_range_that_reaches_past_the_root_still_says_so() {
    // Somebody who typed a range meant it: being told it names nothing is more use.
    let at = a_line_of(3);

    assert!(commits_in(at.path(), "HEAD~10..HEAD", 10).is_err());
}

#[test]
fn a_revspec_is_capped_where_it_was_told_to_be() {
    let at = a_line_of(9);

    let commits = commits_in(at.path(), "HEAD", 3).expect("three of them");

    assert_eq!(
        subjects(at.path(), &commits),
        ["step 9", "step 8", "step 7"]
    );
}

#[test]
fn a_repository_with_one_commit_walks_it_and_stops() {
    let at = a_line_of(0);

    let commits = commits_in(at.path(), "HEAD", 10).expect("the only one");

    assert_eq!(commits.len(), 1);
    assert_eq!(parent_of(at.path(), &commits[0]), None);
}

/// A base, and `n` branches of two commits each off it.
fn a_fan_of(n: usize) -> tempfile::TempDir {
    let at = a_line_of(0);
    let run = |args: &[&str]| {
        let said = Command::new("git")
            .arg("-C")
            .arg(at.path())
            .args(args)
            .output()
            .expect("git runs");
        assert!(said.status.success(), "git {args:?}");
    };
    let base = commits_in(at.path(), "HEAD", 1).expect("the base")[0].clone();
    for which in 1..=n {
        run(&["checkout", "-q", "-b", &format!("variant-{which}"), &base]);
        for step in 1..=2 {
            std::fs::write(at.path().join("a.txt"), format!("{which}-{step}")).expect("a file");
            run(&["add", "-A"]);
            run(&[
                "commit",
                "-q",
                "-m",
                &format!("variant {which}, step {step}"),
            ]);
        }
    }
    run(&["checkout", "-q", &base]);
    at
}

#[test]
fn a_walk_from_one_tip_cannot_see_its_own_siblings() {
    // A sibling is not an ancestor: a branch tool that cannot see them explores one line.
    let at = a_fan_of(3);

    let one = commits_in(at.path(), "HEAD", 50).expect("from the tip");
    let every = commits_in(at.path(), ALL, 50).expect("every branch");

    assert_eq!(
        one.len(),
        1,
        "checked out at the base, its ancestry is itself"
    );
    assert_eq!(every.len(), 7, "the base and three branches of two");
}

#[test]
fn every_line_gets_the_commit_under_it_and_not_just_the_oldest() {
    // Three branches need one under each; stopping at the oldest leaves two with nothing.
    let at = a_fan_of(3);
    let every = commits_in(at.path(), ALL, 50).expect("every branch");

    let under = beneath(at.path(), &every);

    assert!(
        under.is_empty(),
        "the base is already in the walk, so nothing is missing: {under:?}",
    );

    // By name: commits made in one second are not ordered by branch.
    let tips: Vec<String> = (1..=3)
        .map(|which| {
            commits_in(at.path(), &format!("variant-{which}"), 1).expect("a tip")[0].clone()
        })
        .collect();

    assert_eq!(
        beneath(at.path(), &tips).len(),
        3,
        "three lines, three commits underneath them",
    );
}

#[test]
fn a_class_is_spliced_back_into_its_file_and_nothing_around_it_moves() {
    // A panel shows one class and a module holds several: writing it as the whole file
    // drops the imports and the `build()`, and commits that without a word.
    let at = a_line_of(0);
    std::fs::write(
        at.path().join("mod.py"),
        "import somatize\n\n\nclass A:\n    x = 1\n\n\nclass B:\n    y = 2\n",
    )
    .expect("a module");
    for args in [vec!["add", "-A"], vec!["commit", "-q", "-m", "two classes"]] {
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(at.path())
                .args(&args)
                .output()
                .expect("git runs")
                .status
                .success()
        );
    }
    let from = commits_in(at.path(), "HEAD", 1).expect("the commit")[0].clone();

    somatize_tree::revision::forked(
        at.path(),
        &from,
        "variant",
        "mod.py",
        somatize_tree::revision::Splice { line: 4, lines: 2 },
        "class A:\n    x = 99\n",
        "A only",
    )
    .expect("a fork");

    let said = Command::new("git")
        .arg("-C")
        .arg(at.path())
        .args(["show", "variant:mod.py"])
        .output()
        .expect("git runs");
    let after = String::from_utf8_lossy(&said.stdout);

    assert!(after.contains("x = 99"), "the edit landed: {after}");
    assert!(
        after.starts_with("import somatize"),
        "the import survived: {after}"
    );
    assert!(after.contains("class B:"), "the sibling survived: {after}");
    assert!(after.contains("y = 2"), "and so did its body: {after}");
}

#[test]
fn a_fork_leaves_the_branch_it_came_from_exactly_as_it_was() {
    // Nothing here changes a commit; the worst it does is leave an unwanted branch.
    let at = a_line_of(1);
    let before = commits_in(at.path(), "HEAD", 10).expect("before");

    somatize_tree::revision::forked(
        at.path(),
        &before[0],
        "variant",
        "a.txt",
        somatize_tree::revision::Splice { line: 1, lines: 1 },
        "something else\n",
        "a variant",
    )
    .expect("a fork");

    assert_eq!(
        commits_in(at.path(), "HEAD", 10).expect("after"),
        before,
        "the branch it was cut from did not move",
    );
}

#[test]
fn a_splice_that_does_not_fit_is_refused_rather_than_guessed_at() {
    // Splicing at a guessed offset would cut a class in half and commit it.
    let at = a_line_of(0);

    let said = somatize_tree::revision::forked(
        at.path(),
        &commits_in(at.path(), "HEAD", 1).expect("the commit")[0].clone(),
        "variant",
        "a.txt",
        somatize_tree::revision::Splice {
            line: 400,
            lines: 9,
        },
        "whatever",
        "nope",
    );

    assert!(said.is_err());
}

#[test]
fn a_path_that_climbs_out_of_the_repository_is_refused() {
    // Nothing above the repository is any of its business.
    let at = a_line_of(0);
    let from = commits_in(at.path(), "HEAD", 1).expect("the commit")[0].clone();

    for path in ["../escaped.txt", "/etc/passwd", "a/../../out.txt"] {
        assert!(
            somatize_tree::revision::forked(
                at.path(),
                &from,
                "variant",
                path,
                somatize_tree::revision::Splice { line: 1, lines: 1 },
                "x",
                "nope",
            )
            .is_err(),
            "`{path}` should have been refused",
        );
    }
}

#[test]
fn a_file_comes_back_from_the_commit_and_not_from_the_working_tree() {
    // The file on disk is another commit's: showing it here is the worst kind of nearly right.
    let at = a_line_of(2);
    let old = commits_in(at.path(), "HEAD~2..HEAD", 10).expect("a range")[1].clone();
    std::fs::write(at.path().join("a.txt"), "what is there uncommitted").expect("a file");

    let said = somatize_tree::revision::read(at.path(), &old, "a.txt").expect("the file");

    assert_eq!(said, "1");
}

#[test]
fn a_file_comes_back_exactly_as_it_was_written() {
    // Untrimmed: cleaning here eats the trailing blank line git wants, and a file that
    // comes back different is an edit that deletes code silently.
    let at = a_line_of(0);
    let whole = "\n\nclass Head:\n    pass\n\n\n";
    std::fs::write(at.path().join("net.py"), whole).expect("a file");
    let run = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(at.path())
            .args(args)
            .output()
            .expect("git runs");
    };
    run(&["add", "-A"]);
    run(&["commit", "-q", "-m", "net"]);
    let head = commits_in(at.path(), "HEAD", 1).expect("the commit")[0].clone();

    let said = somatize_tree::revision::read(at.path(), &head, "net.py").expect("the file");

    assert_eq!(said, whole);
}

#[test]
fn a_file_that_climbs_out_of_the_repository_is_refused_the_same_as_a_fork() {
    // Reading wherever somebody fancies is half of what writing there is.
    let at = a_line_of(0);
    let from = commits_in(at.path(), "HEAD", 1).expect("the commit")[0].clone();

    for path in ["../escaped.txt", "/etc/passwd", "a/../../out.txt"] {
        assert!(
            somatize_tree::revision::read(at.path(), &from, path).is_err(),
            "`{path}` should have been refused",
        );
    }
}

#[test]
fn a_whole_file_is_a_splice_over_all_of_its_lines() {
    // A file is its own splice, `line: 1` and as many lines as it has — counted as
    // `str::lines` counts, so `"a\nb\n"` is two and asking for three is told no.
    let at = a_line_of(0);
    let whole = "import torch\n\n\nclass Head:\n    pass\n";
    std::fs::write(at.path().join("net.py"), whole).expect("a file");
    let run = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(at.path())
            .args(args)
            .output()
            .expect("git runs");
    };
    run(&["add", "-A"]);
    run(&["commit", "-q", "-m", "net"]);
    let from = commits_in(at.path(), "HEAD", 1).expect("the commit")[0].clone();
    let rewritten = "import torch\n\n\nclass Head:\n    def forward(self, x):\n        return x\n";

    let made = somatize_tree::revision::forked(
        at.path(),
        &from,
        "whole-file",
        "net.py",
        somatize_tree::revision::Splice {
            line: 1,
            lines: whole.lines().count() as u32,
        },
        rewritten,
        "the whole file",
    )
    .expect("the fork");

    assert_eq!(
        somatize_tree::revision::read(at.path(), &made, "net.py").expect("the file"),
        rewritten,
        "exactly what was sent comes back, with nothing around it stuck on",
    );
}
