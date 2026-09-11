//! What an edit did to a graph, said before anybody runs it.
//!
//! Nothing executes a node: every name comes from the recipe, which is what
//! makes asking about ten commits at once affordable.

use clap::{Parser, Subcommand};
use somatize_store::{Digest, Store};
use somatize_tree::bench::{Bench, probed, walking};
use somatize_tree::data;
use somatize_tree::findings::{DOWNSTREAM, Findings, RESETTLED, SALTED, STALE, SUSPECT};
use somatize_tree::journal::Verdict;
use somatize_tree::moves::{Cited, Course, Kind, Moves, Said, Says, Scope, Writing as Written};
use somatize_tree::reasoning;
use somatize_tree::revision;
use somatize_tree::snapshot::Snapshot;
use somatize_tree::trials::{Goal, Trials};
use somatize_tree::walk::Walk;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "somatize-tree", about, version)]
struct Cli {
    #[command(subcommand)]
    doing: Doing,
}

/// What every verb that writes a move takes.
#[derive(Parser)]
struct Writing {
    /// What to call it, which is how `go` and `--under` find it a week later.
    name: String,
    /// What it says. Without it, read from stdin.
    #[arg(short = 'm', long)]
    message: Option<String>,
    /// What it hangs under, multivalued: neither of two questions is the parent.
    #[arg(long = "under", value_name = "MOVE")]
    under: Vec<String>,
    #[command(flatten)]
    at: Where,
}

impl Where {
    /// The bench these flags describe. One place, since `--tree` has to land
    /// after the config is read and before the store is asked.
    fn bench(&self) -> Result<Bench, Box<dyn std::error::Error>> {
        let mut bench = Bench::set_up(&self.repo, self.store.as_deref(), self.given.as_deref())?;
        if let Some(tree) = &self.tree {
            bench.config.tree = Some(tree.clone());
        }
        Ok(bench)
    }
}

/// Where the answers are looked for and kept, shared by every command.
#[derive(Parser)]
struct Where {
    /// The repository. Defaults to the current directory.
    #[arg(long, default_value = ".")]
    repo: PathBuf,
    /// Where probes are remembered and values looked up. Point it at the store
    /// your runs use and a diff also says what is already computed.
    #[arg(long)]
    store: Option<PathBuf>,
    /// The graph's real input. Without it the root hashes `Null`: enough to
    /// compare commits, not enough to look anything up.
    #[arg(long = "input")]
    given: Option<PathBuf>,
    /// What this investigation is called, so several share one store.
    #[arg(long)]
    tree: Option<String>,
    /// The probes themselves, unread, for whoever is building on this.
    #[arg(long)]
    json: bool,
}

#[derive(Subcommand)]
enum Doing {
    /// What changed between two commits, node by node.
    Diff {
        /// The commit to compare from. Any revspec: a sha, a tag, `HEAD~3`.
        before: String,
        /// The commit to compare to. Defaults to the working tree's `HEAD`.
        #[arg(default_value = "HEAD")]
        after: String,
        #[command(flatten)]
        at: Where,
    },
    /// A whole line of exploration: every commit in a range and what it did.
    Log {
        /// Draw the pruned lines too. They fold by default.
        #[arg(long)]
        all_lines: bool,
        /// A range or a revspec. Every branch by default: a walk from one tip
        /// cannot see the siblings three variants of an idea are.
        #[arg(default_value = somatize_tree::revision::ALL)]
        range: String,
        /// How far back, when what was asked is not a range.
        #[arg(long, default_value_t = 10)]
        most: usize,
        #[command(flatten)]
        at: Where,
    },
    /// Writes down what you saw. Markdown, LaTeX, whatever you read later.
    Note {
        /// The commit it is about.
        #[arg(default_value = "HEAD")]
        rev: String,
        /// The note, or stdin, which is how a long one avoids shell quoting.
        #[arg(short = 'm', long)]
        message: Option<String>,
        #[command(flatten)]
        at: Where,
    },
    /// Marks a commit invalid: the only judgement about the code rather than
    /// about where to go next, and everything under it becomes suspect.
    Verdict {
        /// `invalid`. The other three left; it will tell you where.
        verdict: String,
        #[arg(default_value = "HEAD")]
        rev: String,
        /// Why. Worth more than the verdict in six months.
        #[arg(short = 'm', long)]
        message: Option<String>,
        #[command(flatten)]
        at: Where,
    },
    /// Asks a question, the only kind that can stand with nothing under it.
    Ask {
        #[command(flatten)]
        writing: Writing,
    },
    /// Proposes a falsifiable answer to one.
    Suppose {
        #[command(flatten)]
        writing: Writing,
        /// What it is about. Without it, the whole investigation.
        #[arg(long = "about", value_name = "MOVE")]
        about: Vec<String>,
    },
    /// Writes down what was tried. The only kind that touches the record.
    Tried {
        #[command(flatten)]
        writing: Writing,
        /// The commit it ran. Resolved now and kept as a full hash.
        #[arg(long)]
        cites: Option<String>,
        /// The resolved invocation: one commit under two configurations is two
        /// experiments, and git has neither.
        #[arg(long, value_name = "DIGEST")]
        ran: Option<String>,
    },
    /// Writes down what the evidence says.
    Found {
        #[command(flatten)]
        writing: Writing,
        /// The trial it was seen in.
        #[arg(long = "in", value_name = "TRIAL")]
        in_: Option<String>,
    },
    /// Decides what to do about a line. The scope names what is abandoned, which
    /// has to be a move — an attempt nobody ran included.
    Decide {
        /// `pursue`, `abandon` or `superseded`.
        course: String,
        #[command(flatten)]
        writing: Writing,
        /// What is decided about. Required: about everything is not a decision.
        #[arg(long = "about", value_name = "MOVE", required = true)]
        about: Vec<String>,
    },
    /// Hangs a move under another.
    Hang {
        /// The move being hung.
        child: String,
        /// What it hangs under.
        #[arg(long = "under", value_name = "MOVE", required = true)]
        under: Vec<String>,
        #[command(flatten)]
        at: Where,
    },
    /// Says something from one move to another: `answers`, `validates`, …
    Says {
        /// What is speaking.
        from: String,
        /// `answers`, `validates`, `refutes` or `combines`.
        says: String,
        /// What it is speaking to.
        to: String,
        /// It pushes the question along rather than settling it.
        #[arg(long)]
        partly: bool,
        /// Where it holds: opposite signs are a dispute only if they touch.
        #[arg(long = "about", value_name = "MOVE")]
        about: Vec<String>,
        #[command(flatten)]
        at: Where,
    },
    /// Goes to the commit a move ran, on a branch of its own: git asks for a
    /// hash and what anybody remembers is the idea.
    Go {
        /// The move to go to.
        moved: String,
        /// What to call the branch. Defaults to the move's own name.
        #[arg(long)]
        branch: Option<String>,
        #[command(flatten)]
        at: Where,
    },
    /// Keeps the invocation an attempt ran — the other half of a version — by
    /// its content, so writing it twice is one thing kept once.
    Keep {
        /// The file to keep. Without it, read from stdin.
        file: Option<PathBuf>,
        #[command(flatten)]
        at: Where,
    },
    /// The reasoning as it stands, indented by what hangs under what. The same
    /// answer the library draws, so an outline and a figure cannot disagree.
    Moves {
        /// Only what hangs under this one. Everything, by default.
        under: Option<String>,
        /// Open the abandoned lines, which fold by default saying how many.
        #[arg(long)]
        all_lines: bool,
        #[command(flatten)]
        at: Where,
    },
    /// What the commit you are on was for: the moves that cite it.
    Here {
        #[arg(default_value = "HEAD")]
        rev: String,
        #[command(flatten)]
        at: Where,
    },
    /// What was run with one version: trials, which are associated with a commit
    /// rather than versioned by it, and read-only here.
    Trials {
        #[arg(default_value = "HEAD")]
        rev: String,
        /// Which one's curve to draw. Costs a fetch; the list costs a scan.
        #[arg(long)]
        curve: Option<u32>,
        #[command(flatten)]
        at: Where,
    },
    /// What data the store holds under each version, and what is nobody's. **It
    /// deletes nothing**: what is spare is a decision, and decisions are written.
    Data {
        /// Which versions to look at. Every branch by default.
        #[arg(default_value = revision::ALL)]
        range: String,
        /// How far back, when what is asked for is not a range.
        #[arg(long, default_value_t = 10)]
        most: usize,
        #[command(flatten)]
        at: Where,
    },
    /// Everything anybody said about one commit, prose included.
    Show {
        #[arg(default_value = "HEAD")]
        rev: String,
        #[command(flatten)]
        at: Where,
    },
}

fn main() -> ExitCode {
    let done = match &Cli::parse().doing {
        Doing::Diff { before, after, at } => diffing(before, after, at),
        Doing::Log {
            all_lines,
            range,
            most,
            at,
        } => logging(range, *most, *all_lines, at),
        Doing::Note { rev, message, at } => saying(rev, None, message.as_deref(), at),
        Doing::Verdict {
            verdict,
            rev,
            message,
            at,
        } => match Verdict::read(verdict) {
            Some(verdict) => saying(rev, Some(verdict), message.as_deref(), at),
            // Said in full: whoever has the old habit needs to know where what
            // they meant to say went.
            None if matches!(verdict.as_str(), "promising" | "dead-end" | "superseded") => {
                Err(format!(
                    "`{verdict}` is no longer a verdict. It was never something that \
                     happened to the code: it was a decision about where to go next, and \
                     it is now written in the reasoning — with its scope, which says which \
                     line it is about, and its reason — from the view. `invalid` stays here."
                )
                .into())
            }
            None => Err(format!("`{verdict}` is not one: invalid").into()),
        },
        Doing::Ask { writing } => moving(writing, Kind::Question, Carries::default()),
        Doing::Suppose { writing, about } => moving(
            writing,
            Kind::Hypothesis,
            Carries {
                about,
                ..Carries::default()
            },
        ),
        Doing::Tried {
            writing,
            cites,
            ran,
        } => moving(
            writing,
            Kind::Attempt,
            Carries {
                commit: cites.as_deref(),
                ran: ran.as_deref(),
                ..Carries::default()
            },
        ),
        Doing::Found { writing, in_ } => moving(
            writing,
            Kind::Finding,
            Carries {
                trial: in_.as_deref(),
                ..Carries::default()
            },
        ),
        Doing::Decide {
            course,
            writing,
            about,
        } => match Course::read(course) {
            Some(course) => moving(
                writing,
                Kind::Decision,
                Carries {
                    about,
                    course: Some(course),
                    ..Carries::default()
                },
            ),
            None => Err(format!("`{course}` is not one: pursue, abandon, superseded").into()),
        },
        Doing::Hang { child, under, at } => hanging(child, under, at),
        Doing::Says {
            from,
            says,
            to,
            partly,
            about,
            at,
        } => speaking(from, says, to, *partly, about, at),
        Doing::Go { moved, branch, at } => going(moved, branch.as_deref(), at),
        Doing::Keep { file, at } => keeping(file.as_deref(), at),
        Doing::Moves {
            under,
            all_lines,
            at,
        } => outlining(under.as_deref(), *all_lines, at),
        Doing::Here { rev, at } => whying(rev, at),
        Doing::Trials { rev, curve, at } => trialling(rev, *curve, at),
        Doing::Data { range, most, at } => dataing(range, *most, at),
        Doing::Show { rev, at } => showing(rev, at),
    };
    match done {
        Ok(quiet) => match quiet {
            true => ExitCode::SUCCESS,
            // A separate code so a script can branch without parsing the text.
            false => ExitCode::from(1),
        },
        Err(why) => {
            eprintln!("{why}");
            ExitCode::from(2)
        }
    }
}

/// What a kind carries beyond its prose. A struct, since positionally it would
/// be six arguments of which four are `None` at every call site.
#[derive(Default)]
struct Carries<'a> {
    /// Where it holds. Only questions, hypotheses and decisions read it.
    about: &'a [String],
    /// The commit an attempt ran, as a revspec. Resolved before it is kept.
    commit: Option<&'a str>,
    /// The resolved invocation, which is the half of an experiment git has not.
    ran: Option<&'a str>,
    /// The trial a finding was seen in.
    trial: Option<&'a str>,
    /// What a decision decided.
    course: Option<Course>,
}

/// Writes a move, hangs it where it was told, and says where it went.
fn moving(
    writing: &Writing,
    kind: Kind,
    carries: Carries<'_>,
) -> Result<bool, Box<dyn std::error::Error>> {
    let at = &writing.at;
    let bench = at.bench()?;
    let prose = match writing.message.as_deref() {
        Some(said) => said.to_string(),
        // No `-m`, so from stdin, which avoids arguing with a shell over quoting.
        None => std::io::read_to_string(std::io::stdin())?,
    };
    if prose.trim().is_empty() {
        return Err("a move with nothing in it says nothing".into());
    }
    let moves = bench.moves();

    // A full hash and never `HEAD~2`: what ran has to still be it tomorrow.
    let mut cites = Vec::new();
    if let Some(rev) = carries.commit {
        cites.push(Cited {
            what: "commit".into(),
            id: revision::named(&bench.repo, rev)?,
        });
    }
    if let Some(digest) = carries.ran {
        cites.push(Cited {
            what: "artifact".into(),
            id: digest.to_string(),
        });
    }
    if let Some(trial) = carries.trial {
        cites.push(Cited {
            what: "trial".into(),
            id: trial.to_string(),
        });
    }

    // Resolved before anything is written: hanging afterwards left a move in the
    // store under an unknown parent, with its name claimed and unretypable.
    let parents = writing
        .under
        .iter()
        .map(|parent| moves.went(parent))
        .collect::<Result<Vec<_>, _>>()?;

    let id = moves.add(Written {
        scope: reached(&moves, carries.about)?,
        cites,
        course: carries.course,
        ..Written::new(
            kind,
            &writing.name,
            prose.trim(),
            &revision::whoami(&bench.repo),
        )
    })?;
    for parent in parents {
        moves.hang(id, parent)?;
    }

    println!("{} · {kind} · {id}", writing.name);
    Ok(true)
}

/// The scope those names reach, or everything when nobody named any.
fn reached(moves: &Moves, about: &[String]) -> Result<Scope, Box<dyn std::error::Error>> {
    match about.is_empty() {
        true => Ok(Scope::everything()),
        false => {
            let mut roots = Vec::new();
            for name in about {
                roots.push(moves.went(name)?);
            }
            Ok(Scope::of(roots))
        }
    }
}

fn hanging(child: &str, under: &[String], at: &Where) -> Result<bool, Box<dyn std::error::Error>> {
    let bench = at.bench()?;
    let moves = bench.moves();
    let child_id = moves.went(child)?;
    for parent in under {
        moves.hang(child_id, moves.went(parent)?)?;
        println!("{child} · under · {parent}");
    }
    Ok(true)
}

fn speaking(
    from: &str,
    says: &str,
    to: &str,
    partly: bool,
    about: &[String],
    at: &Where,
) -> Result<bool, Box<dyn std::error::Error>> {
    let Some(says) = Says::read(says) else {
        return Err(format!("`{says}` is not one: answers, validates, refutes, combines").into());
    };
    let bench = at.bench()?;
    let moves = bench.moves();
    moves.say(Said {
        from: moves.went(from)?,
        to: moves.went(to)?,
        says,
        scope: reached(&moves, about)?,
        in_part: partly,
    })?;

    println!(
        "{from} · {says}{} · {to}",
        match partly {
            true => " in part",
            false => "",
        }
    );
    Ok(true)
}

/// Goes to the commit a move ran, on a branch of its own.
fn going(
    moved: &str,
    branch: Option<&str>,
    at: &Where,
) -> Result<bool, Box<dyn std::error::Error>> {
    let bench = at.bench()?;
    let moves = bench.moves();
    let id = moves.went(moved)?;
    let known = moves.all()?;
    let one = known.get(&id).ok_or(format!("`{moved}` reaches no move"))?;

    let Some(commit) = one
        .cites
        .iter()
        .find(|cited| cited.what == "commit")
        .map(|cited| cited.id.clone())
    else {
        return Err(format!(
            "`{moved}` cites no commit, so there is nowhere to go — its kind is \
             `{}`, and only an attempt runs one",
            one.kind
        )
        .into());
    };

    // Refused and not carried: the working tree belongs to where somebody was.
    let dirty = revision::dirty(&bench.repo)?;
    if !dirty.is_empty() {
        return Err(format!(
            "there is work here that is not committed, so going would take it somewhere it \
             was not written:\n{dirty}"
        )
        .into());
    }

    let branch = branch.unwrap_or(moved);
    revision::went_to(&bench.repo, branch, &commit)?;

    let short = &commit[..12.min(commit.len())];
    println!(
        "{branch} · at {short} · {}",
        one.prose.lines().next().unwrap_or("")
    );

    // The other half of the version, since a commit says the code and not what
    // was run with it. Printed and never applied: git is not what ran it.
    for cited in one.cites.iter().filter(|cited| cited.what == "artifact") {
        let Some(bytes) = moves.read(&Digest::parse(cited.id.clone()))? else {
            println!("\n  ran with {} · which is not in this store", cited.id);
            continue;
        };
        println!("\n  ran with:");
        for line in String::from_utf8_lossy(&bytes).lines() {
            println!("    {line}");
        }
    }
    Ok(true)
}

/// Keeps an invocation and says what to cite it by.
fn keeping(file: Option<&Path>, at: &Where) -> Result<bool, Box<dyn std::error::Error>> {
    let bench = at.bench()?;
    let text = match file {
        Some(file) => std::fs::read_to_string(file)?,
        None => std::io::read_to_string(std::io::stdin())?,
    };
    if text.trim().is_empty() {
        return Err("an invocation with nothing in it says nothing".into());
    }
    let digest = bench.remembering.put(text.as_bytes())?;
    println!("{digest}");
    Ok(true)
}

/// The reasoning as an indented outline, or as data with `--json`.
fn outlining(
    under: Option<&str>,
    all_lines: bool,
    at: &Where,
) -> Result<bool, Box<dyn std::error::Error>> {
    let bench = at.bench()?;
    let reasoning = bench.reasoning()?;
    if at.json {
        println!("{}", serde_json::to_string_pretty(&reasoning)?);
        return Ok(true);
    }
    if reasoning.moves.is_empty() {
        println!("Nothing has been written down here yet. `somatize-tree ask` starts it.");
        return Ok(true);
    }
    if let Some(name) = under {
        reasoning
            .went(name)
            .ok_or_else(|| format!("nothing here is called `{name}`"))?;
    }
    for line in reasoning::outlined(&reasoning, under, all_lines) {
        println!("{line}");
    }
    Ok(true)
}

/// What this commit was for: the moves that cite it.
fn whying(rev: &str, at: &Where) -> Result<bool, Box<dyn std::error::Error>> {
    let bench = at.bench()?;
    let commit = revision::named(&bench.repo, rev)?;
    let short = &commit[..12.min(commit.len())];

    // From the citations and in no index, which would be the half that goes stale.
    let cited: Vec<_> = bench
        .moves()
        .all()?
        .into_values()
        .filter(|one| {
            one.cites
                .iter()
                .any(|cited| cited.what == "commit" && cited.id == commit)
        })
        .collect();

    match cited.is_empty() {
        // Not that there is no reason: that nobody wrote one down.
        true => println!("{short} · nobody has written down what this was for"),
        false => {
            println!("{short}");
            for one in cited {
                println!(
                    "  {} · {} · {}",
                    one.name,
                    one.kind,
                    one.prose.lines().next().unwrap_or("")
                );
            }
        }
    }
    Ok(true)
}

fn diffing(before: &str, after: &str, at: &Where) -> Result<bool, Box<dyn std::error::Error>> {
    let bench = at.bench()?;
    let probing = bench.probing(at.store.as_deref(), at.given.as_deref());
    let commits = [
        revision::named(&bench.repo, after)?,
        revision::named(&bench.repo, before)?,
    ];
    let known = probed(&bench, &probing, &commits)?;
    let (after, before) = (&known[commits[0].as_str()], &known[commits[1].as_str()]);

    if at.json {
        println!("{}", serde_json::to_string_pretty(&[before, after])?);
        return Ok(true);
    }
    let found = probing.compared(&known, &[(commits[1].clone(), commits[0].clone())])?;
    let found = found.first().cloned().unwrap_or_default();
    report(before, after, &found);
    Ok(found.is_quiet())
}

fn logging(
    range: &str,
    most: usize,
    all_lines: bool,
    at: &Where,
) -> Result<bool, Box<dyn std::error::Error>> {
    let walk = walking(
        &at.bench()?,
        at.store.as_deref(),
        at.given.as_deref(),
        range,
        most,
    )?;
    if at.json {
        // Unfolded: hiding rows for readability would hide them from a program.
        println!("{}", serde_json::to_string_pretty(&walk)?);
        return Ok(true);
    }
    Ok(printed(&walk, all_lines))
}

/// The line of exploration, newest first. Pruning is folding and never deleting,
/// and `--all-lines` brings it back.
fn printed(walk: &Walk, all_lines: bool) -> bool {
    let every: Vec<_> = walk.stops.iter().filter(|stop| !stop.context).collect();
    // What somebody judged does not fold: it is the reason to look again.
    let folded = every.iter().filter(|stop| stop.pruned).count();
    let shown: Vec<_> = if all_lines {
        every
    } else {
        every.into_iter().filter(|stop| !stop.pruned).collect()
    };

    println!("{}   ·   {} commits", walk.built_from, shown.len());
    // And never in silence.
    if folded > 0 && !all_lines {
        println!(
            "{folded} more on pruned lines. Nothing is deleted: `--all-lines` brings them back."
        );
    }
    println!();

    let mut restless = 0;
    for (n, stop) in shown.iter().enumerate() {
        // In this order: what was wrong casts doubt on what the decision leaned on.
        let mut said = Vec::new();
        match stop.verdict {
            Some(verdict) => said.push(verdict.to_string()),
            // Said out loud: inherited doubt is not nobody having looked.
            None if stop.doubted => said.push("under something invalid".to_string()),
            None => {}
        }
        if let Some(course) = stop.decided {
            said.push(course.to_string());
        }
        // Under way apart from finished: a half-done study is not an untouched one.
        if stop.trials.trials > 0 {
            let mut how = format!("{} trials", stop.trials.trials);
            if stop.trials.running > 0 {
                how.push_str(&format!(", {} running", stop.trials.running));
            }
            if let Some(best) = stop.trials.best {
                how.push_str(&format!(", best {best:.4}"));
            } else if let (Some(low), Some(high)) = (stop.trials.lowest, stop.trials.highest) {
                how.push_str(&format!(", between {low:.4} and {high:.4}"));
            }
            said.push(how);
        }
        let judged = if said.is_empty() {
            String::new()
        } else {
            format!("  [{}]", said.join(" · "))
        };
        println!("{}  {}{judged}", stop.short, stop.subject);
        let Some(step) = walk.step_to(&stop.commit) else {
            continue;
        };
        restless += usize::from(!step.found.not_comparable().is_empty());
        // Which commit this steps **from**, since git interleaves three branches
        // and a bare `│` would claim the wrong line.
        let below = shown
            .get(n + 1)
            .is_some_and(|next| next.commit == step.from);
        let from = match below {
            true => String::new(),
            false => {
                // A hash pointing at an undrawn row either says why, or looks lost.
                let cut = walk
                    .stops
                    .iter()
                    .find(|one| one.commit == step.from)
                    .is_some_and(|one| one.pruned && !all_lines);
                format!(
                    "from {}{} · ",
                    &step.from[..12.min(step.from.len())],
                    if cut { " (pruned)" } else { "" }
                )
            }
        };
        println!("     │    {from}{}", stepped(&step.found));
        // Compact: a block of versions would break the one column a walk has.
        if !step.drift.is_empty() {
            println!(
                "     │    ⚠ another environment: {}",
                step.drift
                    .iter()
                    .map(|(what, was, is)| format!("{what} {was} → {is}"))
                    .collect::<Vec<_>>()
                    .join(", "),
            );
        }
    }

    println!();
    match (walk.steps.is_empty(), restless) {
        // *Could not be compared* and *did not change* are two answers, and with
        // no probe only the first is true: `restless` counts steps, and there are
        // none, so this was being said about work nobody looked at.
        (true, _) => {
            println!("Nothing here was compared, so nothing is said about what an edit did.")
        }
        (_, 0) => println!("No step leaves results that cannot be compared with the one before."),
        // Steps and not nodes: one node at three steps is not three nodes.
        (_, n) => println!("{n} of the steps leave results NOT comparable with the one before."),
    }
    restless == 0
}

/// One step of a walk, as a line: where the edit is, and what it left behind.
fn stepped(found: &Findings) -> String {
    if found.is_quiet() {
        return "no changes".into();
    }
    let edit = found.the_edit();
    // Said either way: names moving with nobody typing is a trial of the same
    // variant, and an absence reads as an edit somebody forgot.
    let mut said = vec![match edit.is_empty() {
        true => "no edit".to_string(),
        false => format!("edit: {}", edit.join(", ")),
    }];
    for (finding, called) in [
        (STALE, "⚠ STALE"),
        (SUSPECT, "⚠ suspect"),
        ("UNKNOWN", "cannot be foreseen"),
        ("UNVERSIONED", "unversioned"),
        (RESETTLED, "resettled"),
        (SALTED, "another salt"),
    ] {
        let these = found.saying(finding);
        if !these.is_empty() {
            said.push(format!("{called}: {}", these.join(", ")));
        }
    }
    if edit.is_empty() && said.len() == 1 {
        // Names moved with nothing accounting for it, so it came from above.
        // Only here: listing what inherited an edit is the noise `the_edit` drops.
        said.push(format!(
            "inherited: {}",
            found.saying(DOWNSTREAM).join(", ")
        ));
    }
    said.join(" · ")
}

fn report(before: &Snapshot, after: &Snapshot, found: &Findings) {
    println!(
        "{} → {}   {}",
        before.commit, after.commit, before.built_from
    );
    if before.input == "sentinel" {
        println!(
            "names computed against a sentinel input: comparable with each other, \
             not the names a run would produce"
        );
    }
    drifted(before, after);
    println!();

    if found.is_quiet() {
        println!("  Nothing to say about any node.");
        return;
    }
    let widest = found
        .findings
        .keys()
        .map(String::len)
        .max()
        .unwrap_or_default();
    for (node, said) in &found.findings {
        let mut line = said.join(" · ");
        // The readable form of two digests nobody can act on.
        if let Some([was, is]) = found.declared.get(node) {
            line.push_str(&format!("  ({was} → {is})"));
        }
        println!("  {node:<widest$}  {line}");
    }

    println!();
    let edit = found.the_edit();
    if !edit.is_empty() {
        println!("The edit is in: {}", edit.join(", "));
    }
    let stale = found.saying(STALE);
    match stale.is_empty() {
        true => println!("No node will be handed a cached value that is no longer its own."),
        false => println!(
            "⚠ {} node(s) with the SAME key and other code: the cache will HIT.",
            stale.len(),
        ),
    }
    let not_comparable = found.not_comparable().len();
    if not_comparable > 0 {
        println!("{not_comparable} node(s) with results NOT comparable with the ones before.");
    }
    if !after.unneeded.is_empty() {
        println!(
            "Already computed, would not have to run: {}",
            after.unneeded.join(", "),
        );
    }
}

/// Says so when the two sides were not built against the same thing — a
/// whole-graph fact, since an interpreter moved under all of them at once.
fn drifted(before: &Snapshot, after: &Snapshot) {
    let drift = before.drifted_from(after);
    if drift.is_empty() {
        return;
    }
    println!(
        "⚠ the two sides were probed against different environments, and that is in \
         no commit:"
    );
    for (what, was, is) in drift {
        println!("    {what}: {was} → {is}");
    }
}

/// Writes one thing down about a commit, verdict or not.
fn saying(
    rev: &str,
    verdict: Option<Verdict>,
    message: Option<&str>,
    at: &Where,
) -> Result<bool, Box<dyn std::error::Error>> {
    let bench = at.bench()?;
    // A full hash: what was written about a commit stays about that commit.
    let commit = revision::named(&bench.repo, rev)?;
    let prose = match message {
        Some(said) => said.to_string(),
        // No `-m`, so from stdin, which is how a long note avoids shell quoting.
        None => std::io::read_to_string(std::io::stdin())?,
    };
    if prose.trim().is_empty() && verdict.is_none() {
        return Err("a note with nothing in it says nothing".into());
    }

    let journal = bench.journal();
    let nth = journal.say(
        &commit,
        verdict,
        &revision::whoami(&bench.repo),
        prose.trim(),
    )?;

    let short = &commit[..12.min(commit.len())];
    match verdict {
        Some(verdict) => println!("{short} · {verdict} · said {nth}"),
        None => println!("{short} · note · said {nth}"),
    }
    Ok(true)
}

/// What data sits under each version, and what belongs to none of them.
fn dataing(range: &str, most: usize, at: &Where) -> Result<bool, Box<dyn std::error::Error>> {
    let bench = at.bench()?;
    let Some(store) = at.store.as_deref() else {
        // Said in full: an empty table reads as *nothing is kept* and not as
        // *you have not said where to look*.
        println!("With no `--store` there is nothing to look at: what this attributes");
        println!("are the values a run left kept, and the store is where they are.");
        return Ok(true);
    };
    let kept = somatize_store::Local::at(store)?;
    let commits = revision::commits_in(&bench.repo, range, most)?;
    let probing = bench.probing(at.store.as_deref(), at.given.as_deref());
    let known = probed(&bench, &probing, &commits)?;
    let said = data::under(&kept, &known)?;

    if said.is_empty() {
        println!("The store holds no value from a run yet.");
        return Ok(true);
    }

    // Before the table: without `--given` a probe names against a sentinel, so
    // everything is attributed by fingerprint and the table never says *its own*.
    if known.values().any(|taken| taken.input == "sentinel") {
        println!("Probed against a sentinel, so this attributes by code and not by name:");
        println!("`--given` with the real input is what makes the keys match.");
    }

    // What is nobody's last: it is the last looked at and the first hidden.
    let mut by_commit: BTreeMap<&str, Vec<&data::Belongs>> = BTreeMap::new();
    let mut nobodys: Vec<&data::Belongs> = Vec::new();
    for one in &said {
        match one.is_nobodys() {
            true => nobodys.push(one),
            false => {
                for commit in one.of.keys() {
                    by_commit.entry(commit.as_str()).or_default().push(one);
                }
            }
        }
    }

    let told = revision::told(&bench.repo, &commits);
    for commit in &commits {
        let Some(mine) = by_commit.get(commit.as_str()) else {
            continue;
        };
        let subject = told
            .get(commit)
            .map(|(_, said)| said.as_str())
            .unwrap_or("");
        println!(
            "
{}  {subject}",
            &commit[..12.min(commit.len())]
        );
        for one in mine {
            let how = match one.of.get(commit.as_str()) {
                Some(data::How::Named) => "its own",
                // Different because it is: same code, name not matching, which
                // is another input or another environment.
                _ => "same code",
            };
            println!(
                "  {:<10} {:<10} {how:<13} {}",
                one.node.as_deref().unwrap_or("—"),
                one.fingerprint.as_deref().unwrap_or("—"),
                one.environment.as_deref().unwrap_or("—"),
            );
        }
    }

    if !nobodys.is_empty() {
        println!(
            "
{} from no version looked at:",
            nobodys.len()
        );
        for one in nobodys.iter().take(most) {
            println!(
                "  {:<10} {:<10} {}",
                one.node.as_deref().unwrap_or("—"),
                one.fingerprint.as_deref().unwrap_or("—"),
                one.environment.as_deref().unwrap_or("—"),
            );
        }
        println!();
        println!("Which is not the same as being spare: it may be from a branch nobody");
        println!("looked at, from a commit that is gone, or from an environment that");
        println!("cannot be reproduced.");
    }
    Ok(true)
}

/// A version's trials, and one curve if asked for.
fn trialling(
    rev: &str,
    curve: Option<u32>,
    at: &Where,
) -> Result<bool, Box<dyn std::error::Error>> {
    let bench = at.bench()?;
    let commit = revision::named(&bench.repo, rev)?;
    let tree = bench.config.tree(&bench.repo);
    let goal = bench.config.towards()?;
    let trials = Trials::of(&tree, &bench.remembering).towards(goal);
    let seen = trials.of_commit(&commit)?;

    println!("{}   ·   {} trials", trials.study(&commit), seen.len());
    if seen.is_empty() {
        println!(
            "\nNobody has run anything with this version yet. They are written from \
             somatize,\nwith `study=\"{}\"`.",
            trials.study(&commit)
        );
        return Ok(true);
    }
    println!();
    for one in &seen {
        let state = one.state.as_deref().unwrap_or("?");
        let score = match one.score {
            // A pruned score is real and not comparable with a finished one, and
            // one column silently invites comparing them.
            Some(score) if one.comparable() => format!("{score:>10.4}"),
            Some(score) => format!("{score:>10.4} (pruned)"),
            None => format!("{:>10}", "—"),
        };
        let rescued = if one.attempt > 0 {
            format!("  ·  attempt {}", one.attempt)
        } else {
            String::new()
        };
        println!(
            "  {:>3}  {state:<8}{score}  {}{rescued}",
            one.trial,
            one.point.as_deref().unwrap_or("")
        );
    }

    let done: Vec<f64> = seen
        .iter()
        .filter(|one| one.comparable())
        .filter_map(|one| one.score)
        .collect();
    if !done.is_empty() {
        println!();
        match goal {
            Some(goal) => println!(
                "  The best of {} comparable: {:.4}",
                done.len(),
                goal.best_of(done.iter().copied()).unwrap_or(f64::NAN)
            ),
            // Not *the best*: the direction is in no record.
            None => println!(
                "  {} comparable, between {:.4} and {:.4}. Declare `goal = \"min\"` or \
                 `goal = \"max\"`\n  in soma-tree.toml and it will say which is best.",
                done.len(),
                Goal::Min.best_of(done.iter().copied()).unwrap_or(f64::NAN),
                Goal::Max.best_of(done.iter().copied()).unwrap_or(f64::NAN),
            ),
        }
    }

    if let Some(which) = curve {
        let one = seen
            .iter()
            .find(|one| one.trial == which)
            .ok_or_else(|| format!("there is no trial {which} in {}", trials.study(&commit)))?;
        match trials.curve(one)? {
            Some(drawn) => {
                println!("\n  Trial {which}, {} reports:", drawn.reports.len());
                for (n, value) in drawn.reports.iter().enumerate() {
                    println!("    {n:>4}  {value:.4}");
                }
                if let Some(because) = drawn.because {
                    println!("    stopped because {because}");
                }
            }
            None => println!("\n  The record of trial {which} points at a blob that is not there."),
        }
    }
    Ok(true)
}

/// Everything anybody said about one commit, prose and all.
fn showing(rev: &str, at: &Where) -> Result<bool, Box<dyn std::error::Error>> {
    let bench = at.bench()?;
    let commit = revision::named(&bench.repo, rev)?;
    let journal = bench.journal();

    let short = &commit[..12.min(commit.len())];
    let told = revision::told(&bench.repo, std::slice::from_ref(&commit));
    let said = told
        .get(&commit)
        .map(|(_, said)| said.as_str())
        .unwrap_or_default();
    println!("{short}  {said}");
    // What it was **for** first, from the citations: without it `show` said
    // nobody had mentioned a commit that two attempts cite.
    let cited: Vec<_> = bench
        .moves()
        .all()?
        .into_values()
        .filter(|one| {
            one.cites
                .iter()
                .any(|cited| cited.what == "commit" && cited.id == commit)
        })
        .collect();
    for one in &cited {
        println!(
            "  {} · {} · {}",
            one.name,
            one.kind,
            one.prose.lines().next().unwrap_or("")
        );
    }

    let said: Vec<_> = journal
        .all()?
        .into_iter()
        .filter(|saying| saying.commit == commit)
        .collect();
    if said.is_empty() {
        match cited.is_empty() {
            true => println!("\n  Nobody has said anything about this commit."),
            false => println!("\n  And nobody has written a note or a verdict on it."),
        }
        return Ok(true);
    }
    // The prose is fetched here and only here: the log pays for a scan.
    for saying in &said {
        println!();
        match saying.verdict {
            Some(verdict) => println!("  [{}] {} · {}", saying.nth, verdict, saying.who),
            None => println!("  [{}] note · {}", saying.nth, saying.who),
        }
        for line in journal.read(saying)?.lines() {
            println!("      {line}");
        }
    }
    Ok(true)
}
