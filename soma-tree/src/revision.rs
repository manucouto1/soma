//! A commit, put somewhere it can be imported from.
//!
//! `git` as a subprocess and not `gix`: what is needed is `rev-parse` and a
//! worktree, and a library earns its place when there is work it does better.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A checkout of one commit, removed when it goes out of scope.
pub struct Worktree {
    repo: PathBuf,
    at: PathBuf,
    /// The full hash. `HEAD~2` is not something to print back at somebody.
    commit: String,
}

impl Worktree {
    /// Lays a revspec out under `beneath`, named by the caller and detached:
    /// both sides of a comparison may be the same commit, and git refuses two
    /// worktrees of one under one name.
    pub fn of(repo: &Path, revspec: &str, beneath: &Path, as_: &str) -> Result<Self, Trouble> {
        let commit = git(
            repo,
            &["rev-parse", "--verify", &format!("{revspec}^{{commit}}")],
        )
        .map_err(|said| Trouble::NoSuchRevision {
            revspec: revspec.to_string(),
            said,
        })?;
        let at = beneath.join(as_);
        git(
            repo,
            &[
                "worktree",
                "add",
                "--detach",
                "--quiet",
                &at.display().to_string(),
                &commit,
            ],
        )
        .map_err(|said| Trouble::NoWorktree {
            commit: commit.clone(),
            said,
        })?;
        Ok(Self {
            repo: repo.to_path_buf(),
            at,
            commit,
        })
    }

    pub fn path(&self) -> &Path {
        &self.at
    }

    /// The short hash, which is what a person reads.
    pub fn named(&self) -> &str {
        &self.commit[..12.min(self.commit.len())]
    }

    /// The whole hash, since twelve characters are too few to key a cache on.
    pub fn commit(&self) -> &str {
        &self.commit
    }
}

impl Drop for Worktree {
    fn drop(&mut self) {
        // git keeps a record of a worktree left behind and refuses the next
        // `add`; said out loud because the fix is `git worktree prune`.
        let removing = git(
            &self.repo,
            &[
                "worktree",
                "remove",
                "--force",
                &self.at.display().to_string(),
            ],
        );
        if let Err(said) = removing {
            eprintln!(
                "the worktree at {} could not be removed: {said}\n\
                 `git worktree prune` in {} clears the record it left.",
                self.at.display(),
                self.repo.display(),
            );
        }
    }
}

/// What to ask for when what is wanted is the whole investigation.
pub const ALL: &str = "--all";

/// The commits to walk, newest first. [`ALL`] is the default: a range would be
/// an unknown-revision error in a repository with fewer commits than it names.
pub fn commits_in(repo: &Path, asked: &str, most: usize) -> Result<Vec<String>, Trouble> {
    let capped = most.to_string();
    let how: Vec<&str> = match (asked, asked.contains("..")) {
        // Every branch: a walk from one tip follows ancestry and cannot see the
        // siblings three variants of one idea actually are.
        (ALL, _) => vec!["rev-list", "--all", "-n", &capped],
        (_, true) => vec!["rev-list", asked],
        (_, false) => vec!["rev-list", "-n", &capped, asked],
    };
    let said = git(repo, &how).map_err(|said| Trouble::NoSuchRevision {
        revspec: asked.to_string(),
        said,
    })?;
    Ok(said.lines().map(str::to_string).collect())
}

/// The commit under each of these that is not one of them — one per branch,
/// since every line needs something of its own to be compared against.
pub fn beneath(repo: &Path, commits: &[String]) -> Vec<String> {
    let inside: std::collections::HashSet<&str> = commits.iter().map(String::as_str).collect();
    let mut under: Vec<String> = parents_of(repo, commits)
        .into_iter()
        .flat_map(|(_, parents)| parents)
        .filter(|parent| !inside.contains(parent.as_str()))
        .collect();
    under.sort();
    under.dedup();
    under
}

/// The commit before this one, reaching past the range as `git log -p` does.
pub fn parent_of(repo: &Path, commit: &str) -> Option<String> {
    git(repo, &["rev-parse", "--verify", &format!("{commit}^")]).ok()
}

/// The full hash a revspec names, resolved before anything is written down:
/// `HEAD~2` is another commit tomorrow.
pub fn named(repo: &Path, revspec: &str) -> Result<String, Trouble> {
    git(
        repo,
        &["rev-parse", "--verify", &format!("{revspec}^{{commit}}")],
    )
    .map_err(|said| Trouble::NoSuchRevision {
        revspec: revspec.to_string(),
        said,
    })
}

/// One file as that commit had it, via `git show`, so no worktree is needed.
/// Nothing is trimmed: a file that comes back different deletes code silently.
pub fn read(repo: &Path, commit: &str, file: &str) -> Result<String, Trouble> {
    let of = |said: String| Trouble::NoSuchFile {
        file: file.to_string(),
        said,
    };
    within(file).map_err(of)?;
    let said = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["show", &format!("{commit}:{file}")])
        .output()
        .map_err(|why| of(format!("git could not be run: {why}")))?;
    match said.status.success() {
        true => Ok(String::from_utf8_lossy(&said.stdout).into_owned()),
        false => Err(of(String::from_utf8_lossy(&said.stderr).trim().to_string())),
    }
}

/// The path, checked to be inside the repository: one with `..` in it leaves.
fn within(file: &str) -> Result<PathBuf, String> {
    let inside = PathBuf::from(file);
    match inside.is_absolute() || inside.components().any(|of| of.as_os_str() == "..") {
        true => Err(format!("`{file}` is not a path inside the repository")),
        false => Ok(inside),
    }
}

/// Who each commit comes from, in one call: a range flattens the DAG's edges.
pub fn parents_of(repo: &Path, commits: &[String]) -> Vec<(String, Vec<String>)> {
    let mut asking = vec!["rev-list", "--no-walk", "--parents"];
    asking.extend(commits.iter().map(String::as_str));
    git(repo, &asking)
        .map(|said| {
            said.lines()
                .filter_map(|line| {
                    let mut of = line.split_whitespace().map(str::to_string);
                    Some((of.next()?, of.collect()))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Which lines of a file one class occupies.
#[derive(Debug, Clone, Copy)]
pub struct Splice {
    /// 1-based, as `inspect.getsourcelines` and every editor count.
    pub line: u32,
    pub lines: u32,
}

impl Splice {
    /// The whole file with those lines swapped for `what`.
    fn into(self, whole: &str, what: &str) -> Result<String, String> {
        let lines: Vec<&str> = whole.lines().collect();
        let from = self.line.saturating_sub(1) as usize;
        let to = from + self.lines as usize;
        if from > lines.len() || to > lines.len() {
            // Refusing, since splicing at a guessed offset cuts a class in half.
            return Err(format!(
                "lines {}..{} are not in a file of {}: the source moved since it was read",
                self.line,
                to,
                lines.len()
            ));
        }
        let mut said = lines[..from].to_vec();
        said.extend(what.trim_end_matches('\n').lines());
        said.extend_from_slice(&lines[to..]);
        let mut out = said.join("\n");
        // A file git is happy with ends in a newline, and so did this one.
        if whole.ends_with('\n') {
            out.push('\n');
        }
        Ok(out)
    }
}

/// A checkout of `from` with one class replaced, shared by checking and forking
/// so that what is measured is the tree that would be committed.
pub fn laid_out(
    repo: &Path,
    from: &str,
    branch: Option<&str>,
    file: &str,
    at: Splice,
    what: &str,
) -> Result<(tempfile::TempDir, PathBuf), Trouble> {
    let named = branch.unwrap_or("");
    let of = |said: String| Trouble::NoSuchBranch {
        branch: named.to_string(),
        said,
    };
    if let Some(branch) = branch
        && (branch.is_empty() || branch.starts_with('-') || branch.contains(".."))
    {
        return Err(of(
            "a branch name cannot be empty, start with `-`, or contain `..`".into(),
        ));
    }
    let inside = within(file).map_err(of)?;

    let held = tempfile::tempdir().map_err(|why| Trouble::NoWorktree {
        commit: from.to_string(),
        said: why.to_string(),
    })?;
    let working = held.path().join("apart");
    let mut how = vec!["worktree", "add", "--quiet"];
    if let Some(branch) = branch {
        how.extend(["-b", branch]);
    } else {
        how.push("--detach");
    }
    let at_path = working.display().to_string();
    how.extend([at_path.as_str(), from]);
    git(repo, &how).map_err(of)?;

    let writing = working.join(&inside);
    // The panel shows one class of four: writing it back drops the rest.
    let spliced = std::fs::read_to_string(&writing)
        .map_err(|why| of(why.to_string()))
        .and_then(|whole| at.into(&whole, what).map_err(of))?;
    std::fs::write(&writing, spliced).map_err(|why| of(why.to_string()))?;
    Ok((held, working))
}

/// Takes a worktree back out, so the next `add` on that commit is not refused.
pub fn forget(repo: &Path, working: &Path) -> Result<String, String> {
    git(
        repo,
        &[
            "worktree",
            "remove",
            "--force",
            &working.display().to_string(),
        ],
    )
}

/// Cuts a branch at `from`, replaces one class, and commits. **Editing is
/// forking**: nothing existing is touched, and it happens in its own worktree.
pub fn forked(
    repo: &Path,
    from: &str,
    branch: &str,
    file: &str,
    at: Splice,
    what: &str,
    said: &str,
) -> Result<String, Trouble> {
    let (_held, working) = laid_out(repo, from, Some(branch), file, at, what)?;
    let of = |trouble: String| Trouble::NoSuchBranch {
        branch: branch.to_string(),
        said: trouble,
    };
    let done = git(&working, &["add", "--", file])
        .and_then(|_| git(&working, &["commit", "-q", "-m", said]))
        .and_then(|_| git(&working, &["rev-parse", "HEAD"]));

    // The branch stays even on failure: it is the only trace of the attempt.
    let _ = git(
        repo,
        &[
            "worktree",
            "remove",
            "--force",
            &working.display().to_string(),
        ],
    );
    done.map_err(of)
}

/// Who is saying it. Git's idea of who you are, or the account's.
pub fn whoami(repo: &Path) -> String {
    git(repo, &["config", "user.name"])
        .ok()
        .filter(|said| !said.is_empty())
        .or_else(|| std::env::var("USER").ok())
        .unwrap_or_else(|| "nobody".to_string())
}

/// What each commit was called and when. The time is not decoration: within one
/// second `rev-list` falls back to ref order, so branches look chronological.
pub fn told(repo: &Path, commits: &[String]) -> HashMap<String, (u64, String)> {
    let mut asking = vec!["log", "--no-walk", "--format=%H%x00%ct%x00%s"];
    asking.extend(commits.iter().map(String::as_str));
    git(repo, &asking)
        .map(|said| {
            said.lines()
                .filter_map(|line| {
                    let mut of = line.split('\0');
                    let commit = of.next()?.to_string();
                    let when = of.next()?.parse().ok()?;
                    Some((commit, (when, of.next().unwrap_or_default().to_string())))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Runs git in a repo and returns its trimmed output.
fn git(repo: &Path, args: &[&str]) -> Result<String, String> {
    let said = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .map_err(|why| format!("git could not be run: {why}"))?;
    match said.status.success() {
        true => Ok(String::from_utf8_lossy(&said.stdout).trim().to_string()),
        false => Err(String::from_utf8_lossy(&said.stderr).trim().to_string()),
    }
}

#[derive(Debug)]
pub enum Trouble {
    NoSuchRevision { revspec: String, said: String },
    NoSuchFile { file: String, said: String },
    NoWorktree { commit: String, said: String },
    NoSuchBranch { branch: String, said: String },
}

impl fmt::Display for Trouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSuchRevision { revspec, said } => {
                write!(f, "`{revspec}` is not a commit here: {said}")
            }
            Self::NoSuchFile { file, said } => {
                write!(f, "`{file}` could not be read: {said}")
            }
            Self::NoWorktree { commit, said } => {
                write!(f, "{commit} could not be laid out: {said}")
            }
            Self::NoSuchBranch { branch, said } => {
                write!(f, "`{branch}` could not be cut: {said}")
            }
        }
    }
}

impl std::error::Error for Trouble {}

/// What is tracked and changed, asked before going anywhere. Untracked is not
/// it: refusing over a scratch notebook would make the verb unusable.
pub fn dirty(repo: &Path) -> Result<String, Trouble> {
    git(repo, &["status", "--porcelain", "--untracked-files=no"]).map_err(|said| {
        Trouble::NoWorktree {
            commit: "HEAD".into(),
            said,
        }
    })
}

/// Cuts a branch at that commit and moves onto it — its own and never an
/// existing one, which would extend a line nobody was extending.
pub fn went_to(repo: &Path, branch: &str, commit: &str) -> Result<(), Trouble> {
    // Asked, not read off the failure: git speaks the caller's language, and
    // matching `already exists` said nothing on a machine saying `ya existe`.
    if git(
        repo,
        &["rev-parse", "--verify", &format!("refs/heads/{branch}")],
    )
    .is_ok()
    {
        return Err(Trouble::NoSuchBranch {
            branch: branch.to_string(),
            said: format!(
                "`{branch}` is already a branch. Arriving at a version that has been measured \
                 is arriving to make the next variant, so this never joins a line somebody is \
                 already on — name another with `--branch`"
            ),
        });
    }
    git(repo, &["checkout", "-q", "-b", branch, commit])
        .map(|_| ())
        .map_err(|said| Trouble::NoSuchBranch {
            branch: branch.to_string(),
            said,
        })
}
