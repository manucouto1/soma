//! The reasoning: questions, hypotheses, attempts, findings and decisions.
//!
//! A **DAG**, since one attempt answers two live questions and a duplicated node
//! is two that drift — hence cycles refused as they are written. Everything
//! carries a scope, so *validated* and *refuted* are two facts unless they touch.

use serde::{Deserialize, Serialize};
use somatize_store::{Bound as Record, Digest, Meta, Store};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;

/// Slots to try before giving up. A bound on a race, not on a queue.
const PATIENCE: u32 = 32;

/// What identifies a move: its slot, since a move is mutable and cannot be
/// addressed by content.
pub type MoveId = u32;

/// The five kinds, and there are no more.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
    /// What is not known. The only kind that can stand with nothing under it.
    Question,
    /// A proposed, falsifiable answer: it gets validated or refuted.
    Hypothesis,
    /// What was tried, citing layer 1. The only kind that touches it.
    Attempt,
    /// What the evidence says, and where the verb edges come from.
    Finding,
    /// What is done about it, apart from the finding people can agree on.
    Decision,
}

impl Kind {
    /// `a` or `an`. Only `Attempt` takes `an`, and it is the one these messages
    /// reach for most, so `a attempt` was what almost everybody saw.
    pub fn article(&self) -> &'static str {
        match self {
            Self::Attempt => "an",
            _ => "a",
        }
    }

    pub fn read(said: &str) -> Option<Self> {
        match said {
            "question" => Some(Self::Question),
            "hypothesis" => Some(Self::Hypothesis),
            "attempt" => Some(Self::Attempt),
            "finding" => Some(Self::Finding),
            "decision" => Some(Self::Decision),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Question => "question",
            Self::Hypothesis => "hypothesis",
            Self::Attempt => "attempt",
            Self::Finding => "finding",
            Self::Decision => "decision",
        }
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What something is about: roots and whatever hangs under them. Roots and not
/// a free set, which is what makes *do they overlap?* a walk.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Scope(pub BTreeSet<MoveId>);

impl Scope {
    /// About everything. What makes a general question general.
    pub fn everything() -> Self {
        Self(BTreeSet::new())
    }

    pub fn of(roots: impl IntoIterator<Item = MoveId>) -> Self {
        Self(roots.into_iter().collect())
    }

    pub fn is_everything(&self) -> bool {
        self.0.is_empty()
    }

    /// The moves it covers: its roots and everything hanging under them.
    pub fn covers(&self, under: &Undernath) -> HashSet<MoveId> {
        let mut reached = HashSet::new();
        let mut asking: Vec<MoveId> = self.0.iter().copied().collect();
        while let Some(one) = asking.pop() {
            if !reached.insert(one) {
                continue;
            }
            asking.extend(under.children_of(one));
        }
        reached
    }

    /// Whether two scopes touch, which is what separates a contradiction.
    pub fn touches(&self, other: &Self, under: &Undernath) -> bool {
        // What covers everything touches everything, including another such.
        if self.is_everything() || other.is_everything() {
            return true;
        }
        let mine = self.covers(under);
        other.covers(under).iter().any(|one| mine.contains(one))
    }
}

/// What a finding says, and towards what.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Says {
    /// Towards a question.
    Answers,
    /// Towards a hypothesis.
    Validates,
    /// Towards a hypothesis.
    Refutes,
    /// From an attempt to what it composes — not `under`, so *each worked alone,
    /// together they cancel* reads as what it is.
    Combines,
}

impl Says {
    pub fn read(said: &str) -> Option<Self> {
        match said {
            "answers" => Some(Self::Answers),
            "validates" => Some(Self::Validates),
            "refutes" => Some(Self::Refutes),
            "combines" => Some(Self::Combines),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Answers => "answers",
            Self::Validates => "validates",
            Self::Refutes => "refutes",
            Self::Combines => "combines",
        }
    }

    /// Who may say it and to whom: a `validates` at an attempt means nothing.
    fn between(&self) -> (&'static [Kind], &'static [Kind]) {
        match self {
            Self::Answers => (&[Kind::Finding], &[Kind::Question]),
            Self::Validates | Self::Refutes => (&[Kind::Finding], &[Kind::Hypothesis]),
            Self::Combines => (&[Kind::Attempt], &[Kind::Attempt]),
        }
    }
}

impl fmt::Display for Says {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One thing said from a move towards another.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Said {
    pub from: MoveId,
    pub to: MoveId,
    pub says: Says,
    /// Where it holds. Almost never everywhere, and that is the point.
    #[serde(default)]
    pub scope: Scope,
    /// Whether it settles the question or only pushes it.
    #[serde(default)]
    pub in_part: bool,
}

/// What was decided about a line. These were verdicts on a commit and were never
/// the code's; `invalid` really is, and stays in the journal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Course {
    /// Carry on this way, only needed to take an abandonment back.
    Pursue,
    /// Explored and not worth carrying on. Kept, never deleted: it is what stops
    /// the same dead end being discovered again.
    Abandon,
    /// Somebody did it better elsewhere. Not wrong, not the way.
    Superseded,
}

impl Course {
    pub fn read(said: &str) -> Option<Self> {
        match said {
            "pursue" => Some(Self::Pursue),
            "abandon" => Some(Self::Abandon),
            "superseded" => Some(Self::Superseded),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pursue => "pursue",
            Self::Abandon => "abandon",
            Self::Superseded => "superseded",
        }
    }
}

impl fmt::Display for Course {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A move, without its edges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Move {
    pub id: MoveId,
    /// What its author calls it, unique within the tree. The id identifies a move
    /// only while somebody holds it in a variable, and a word is what makes `go`
    /// possible a week later.
    pub name: String,
    pub kind: Kind,
    /// What it is about. Only questions and hypotheses carry one.
    #[serde(default)]
    pub scope: Scope,
    pub prose: String,
    /// What it cites of the record. Only an attempt and a finding do: the rest
    /// are about moves, and a question pointing at a commit means nothing.
    #[serde(default)]
    pub cites: Vec<Cited>,
    /// What was decided. Only a [`Kind::Decision`] carries one.
    #[serde(default)]
    pub course: Option<Course>,
    pub who: String,
    pub when: u64,
}

/// A move being written, before the store gives it an id. A struct and not seven
/// arguments, which would be four call sites of `None, Vec::new(), None`.
pub struct Writing<'a> {
    pub kind: Kind,
    /// Unique within the tree. See [`Move::name`].
    pub name: &'a str,
    pub prose: &'a str,
    pub who: &'a str,
    /// Everything, unless this is a question, a hypothesis or a decision.
    pub scope: Scope,
    /// Only an attempt and a finding may carry one.
    pub cites: Vec<Cited>,
    /// Only a decision may carry one.
    pub course: Option<Course>,
}

impl<'a> Writing<'a> {
    /// The ordinary case: about everything, citing nothing, deciding nothing.
    pub fn new(kind: Kind, name: &'a str, prose: &'a str, who: &'a str) -> Self {
        Self {
            kind,
            name,
            prose,
            who,
            scope: Scope::everything(),
            cites: Vec::new(),
            course: None,
        }
    }
}

/// One piece of evidence from layer 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cited {
    /// `commit`, `trial`, `artifact`. Open: this layer keeps it without learning it.
    pub what: String,
    pub id: String,
}

/// How a question stands. **Derived, never stored**: the previous fact is what
/// sends a hypothesis back to open when its refutation is invalidated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Standing {
    /// Nobody has said anything yet.
    Open,
    /// Answered, and fully.
    Answered,
    /// Pushed along: everything that reached it said *in part*.
    Partly,
    Validated,
    PartlyValidated,
    Refuted,
    PartlyRefuted,
    /// Opposite-sign edges with scopes that touch, which a field cannot express.
    Disputed,
    /// Validated in some situations and refuted in others, without touching: the
    /// answer **depends**, which `Partly` hid under a half-answered question.
    Depends,
}

impl Standing {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Answered => "answered",
            Self::Partly => "partly",
            Self::Validated => "validated",
            Self::PartlyValidated => "partly-validated",
            Self::Refuted => "refuted",
            Self::PartlyRefuted => "partly-refuted",
            Self::Disputed => "disputed",
            Self::Depends => "depends",
        }
    }
}

impl fmt::Display for Standing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Who hangs under whom: an index over `under`, walkable both ways.
#[derive(Debug, Default)]
pub struct Undernath {
    over: BTreeMap<MoveId, BTreeSet<MoveId>>,
    below: BTreeMap<MoveId, BTreeSet<MoveId>>,
}

impl Undernath {
    pub fn add(&mut self, child: MoveId, parent: MoveId) {
        self.over.entry(child).or_default().insert(parent);
        self.below.entry(parent).or_default().insert(child);
    }

    pub fn parents_of(&self, child: MoveId) -> Vec<MoveId> {
        self.over
            .get(&child)
            .into_iter()
            .flatten()
            .copied()
            .collect()
    }

    pub fn children_of(&self, parent: MoveId) -> Vec<MoveId> {
        self.below
            .get(&parent)
            .into_iter()
            .flatten()
            .copied()
            .collect()
    }

    /// Whether `maybe` is above `one`: what it takes to refuse a cycle before
    /// writing it, since one hangs every later walk.
    pub fn is_over(&self, maybe: MoveId, one: MoveId) -> bool {
        let mut seen = HashSet::new();
        let mut asking = vec![one];
        while let Some(which) = asking.pop() {
            if which == maybe && !seen.is_empty() {
                return true;
            }
            if !seen.insert(which) {
                continue;
            }
            asking.extend(self.parents_of(which));
        }
        false
    }
}

/// The reasoning of one investigation, kept in a store.
pub struct Moves<'a> {
    kept: &'a dyn Store,
    tree: String,
}

impl<'a> Moves<'a> {
    pub fn of(tree: impl Into<String>, kept: &'a dyn Store) -> Self {
        Self {
            kept,
            tree: tree.into(),
        }
    }

    fn named(&self, id: MoveId, what: &str, nth: u32) -> String {
        format!("exp/{}/move/{id}/{what}/{nth}", self.tree)
    }

    /// Writes a new move, claiming its slot as a trial does: two at once get two
    /// moves and not one lost.
    pub fn add(&self, writing: Writing<'_>) -> Result<MoveId, Trouble> {
        let Writing {
            kind,
            name,
            prose,
            who,
            scope,
            cites,
            course,
        } = writing;
        if course.is_some() && kind != Kind::Decision {
            return Err(Trouble::NotADecision { kind });
        }
        let name = name.trim();
        let first = self.all()?.keys().copied().max().map_or(0, |last| last + 1);

        // `claim` and not read-then-write, or two moves answer to one word with
        // the store saying nothing. If the slot loop gives up the name is left
        // held, which `went` reports as reaching nothing rather than as silence.
        let held = self.holds(name, first)?;
        if let Some(by) = held {
            return Err(Trouble::NameTaken {
                name: name.to_string(),
                by,
            });
        }

        for id in first..first + PATIENCE {
            let body = Move {
                id,
                name: name.to_string(),
                kind,
                scope: scope.clone(),
                prose: prose.trim().to_string(),
                cites: cites.clone(),
                course,
                who: who.to_string(),
                when: 0,
            };
            let bytes =
                serde_json::to_vec(&body).map_err(|why| Trouble::Garbled(why.to_string()))?;
            let digest = self.kept.put(&bytes).map_err(Trouble::Store)?;
            let mut meta: Meta = vec![
                ("what".into(), "move".into()),
                ("kind".into(), kind.to_string()),
                ("who".into(), who.to_string()),
            ];
            if let Some(course) = course {
                meta.push(("course".into(), course.to_string()));
            }
            if self
                .kept
                .claim(&self.named(id, "said", 0), &digest, meta)
                .map_err(Trouble::Store)?
            {
                if id != first {
                    // Ours to overwrite: nobody else got past the claim above.
                    self.point(name, id)?;
                }
                return Ok(id);
            }
        }
        Err(Trouble::Crowded)
    }

    /// Where a name lives: its own record, since answering it by scanning would
    /// make the cheapest question in the tool cost the most expensive read.
    fn calls(&self, name: &str) -> String {
        format!("exp/{}/named/{name}", self.tree)
    }

    /// Takes the name for this id, or says who already has it.
    fn holds(&self, name: &str, id: MoveId) -> Result<Option<MoveId>, Trouble> {
        let digest = self
            .kept
            .put(id.to_string().as_bytes())
            .map_err(Trouble::Store)?;
        let meta: Meta = vec![
            ("what".into(), "names".into()),
            ("move".into(), id.to_string()),
        ];
        match self
            .kept
            .claim(&self.calls(name), &digest, meta)
            .map_err(Trouble::Store)?
        {
            true => Ok(None),
            false => Ok(Some(self.went(name)?)),
        }
    }

    /// Points an already-held name at the id it ended up with.
    fn point(&self, name: &str, id: MoveId) -> Result<(), Trouble> {
        let digest = self
            .kept
            .put(id.to_string().as_bytes())
            .map_err(Trouble::Store)?;
        let meta: Meta = vec![
            ("what".into(), "names".into()),
            ("move".into(), id.to_string()),
        ];
        self.kept
            .bind(&self.calls(name), &digest, meta)
            .map_err(Trouble::Store)
    }

    /// The move that name reaches. One lookup, no scan.
    pub fn went(&self, name: &str) -> Result<MoveId, Trouble> {
        let name = name.trim();
        let bound = self
            .kept
            .resolve(&self.calls(name))
            .map_err(Trouble::Store)?
            .ok_or_else(|| Trouble::NoSuchName {
                name: name.to_string(),
            })?;
        let bytes = self
            .kept
            .get(&bound.digest)
            .map_err(Trouble::Store)?
            .ok_or_else(|| Trouble::NoSuchName {
                name: name.to_string(),
            })?;
        String::from_utf8_lossy(&bytes)
            .trim()
            .parse()
            .map_err(|_| Trouble::Garbled(format!("`{name}` does not name a move")))
    }

    /// Rewords a move: a new slot and the last wins. `None` leaves a field as it
    /// was, and a scope has to be correctable or a decision reaches no commit.
    pub fn reword(
        &self,
        id: MoveId,
        prose: Option<&str>,
        scope: Option<Scope>,
        course: Option<Course>,
        who: &str,
    ) -> Result<u32, Trouble> {
        let mut body = self.all()?.remove(&id).ok_or(Trouble::NoSuchMove { id })?;
        if course.is_some() && body.kind != Kind::Decision {
            return Err(Trouble::NotADecision { kind: body.kind });
        }
        if let Some(prose) = prose {
            body.prose = prose.trim().to_string();
        }
        if let Some(scope) = scope {
            body.scope = scope;
        }
        if course.is_some() {
            body.course = course;
        }
        self.redrafted(id, body, who)
    }

    /// Writes one drafting of a move into the next slot.
    fn redrafted(&self, id: MoveId, mut body: Move, who: &str) -> Result<u32, Trouble> {
        body.who = who.to_string();
        let bytes = serde_json::to_vec(&body).map_err(|why| Trouble::Garbled(why.to_string()))?;
        let digest = self.kept.put(&bytes).map_err(Trouble::Store)?;
        let first = self.slots(id, "said")? + 1;
        for nth in first..first + PATIENCE {
            let mut meta: Meta = vec![
                ("what".into(), "move".into()),
                ("kind".into(), body.kind.to_string()),
                ("who".into(), who.to_string()),
            ];
            // The same meta `add` writes: a poorer record lies about what is under.
            if let Some(course) = body.course {
                meta.push(("course".into(), course.to_string()));
            }
            if self
                .kept
                .claim(&self.named(id, "said", nth), &digest, meta)
                .map_err(Trouble::Store)?
            {
                return Ok(nth);
            }
        }
        Err(Trouble::Crowded)
    }

    /// Adds evidence, which arrives after the attempt because the trials run
    /// afterwards. Citing the same thing twice does not duplicate it.
    pub fn cite(&self, id: MoveId, cited: Cited, who: &str) -> Result<u32, Trouble> {
        let known = self.all()?;
        let body = known.get(&id).ok_or(Trouble::NoSuchMove { id })?;
        if !matches!(body.kind, Kind::Attempt | Kind::Finding) {
            return Err(Trouble::CannotCite { kind: body.kind });
        }
        if body.cites.contains(&cited) {
            return self.slots(id, "said");
        }
        let mut body = body.clone();
        body.cites.push(cited);
        self.redrafted(id, body, who)
    }

    /// Hangs a move under another, refusing a cycle here, where it is cheap.
    pub fn hang(&self, child: MoveId, parent: MoveId) -> Result<(), Trouble> {
        if child == parent {
            return Err(Trouble::Circular { child, parent });
        }
        let known = self.all()?;
        for one in [child, parent] {
            if !known.contains_key(&one) {
                return Err(Trouble::NoSuchMove { id: one });
            }
        }
        if self.under()?.is_over(child, parent) {
            return Err(Trouble::Circular { child, parent });
        }
        self.bind(
            child,
            "under",
            &parent.to_string(),
            &[("parent", &parent.to_string())],
        )
    }

    /// Says something from a move towards another.
    pub fn say(&self, said: Said) -> Result<(), Trouble> {
        let known = self.all()?;
        let (from, to) = (
            known
                .get(&said.from)
                .ok_or(Trouble::NoSuchMove { id: said.from })?,
            known
                .get(&said.to)
                .ok_or(Trouble::NoSuchMove { id: said.to })?,
        );
        let (says_from, says_to) = said.says.between();
        if !says_from.contains(&from.kind) || !says_to.contains(&to.kind) {
            return Err(Trouble::Nonsense {
                says: said.says,
                from: from.kind,
                to: to.kind,
            });
        }
        let body = serde_json::to_vec(&said).map_err(|why| Trouble::Garbled(why.to_string()))?;
        let digest = self.kept.put(&body).map_err(Trouble::Store)?;
        let target = said.to.to_string();
        let says = said.says.to_string();
        self.bound(
            said.from,
            "says",
            &digest,
            &[("says", says.as_str()), ("to", target.as_str())],
        )
    }

    /// Every move, by id, with its latest drafting.
    pub fn all(&self) -> Result<BTreeMap<MoveId, Move>, Trouble> {
        let under = format!("exp/{}/move/", self.tree);
        let mut latest: BTreeMap<MoveId, (u32, Digest, u64)> = BTreeMap::new();
        for bound in self.kept.bound().map_err(Trouble::Store)? {
            // A store holds whatever anybody put in it, so this is a question.
            let Some(rest) = bound.name.strip_prefix(&under) else {
                continue;
            };
            let Some((id, nth)) = rest.split_once("/said/") else {
                continue;
            };
            let (Ok(id), Ok(nth)) = (id.parse::<MoveId>(), nth.parse::<u32>()) else {
                continue;
            };
            match latest.get(&id) {
                Some((had, _, _)) if *had >= nth => {}
                _ => {
                    latest.insert(id, (nth, bound.digest, bound.when));
                }
            }
        }

        let mut said = BTreeMap::new();
        for (id, (_, digest, when)) in latest {
            let Some(bytes) = self.kept.get(&digest).map_err(Trouble::Store)? else {
                continue;
            };
            if let Ok(mut body) = serde_json::from_slice::<Move>(&bytes) {
                body.when = when;
                said.insert(id, body);
            }
        }
        Ok(said)
    }

    /// The index of who hangs under whom.
    pub fn under(&self) -> Result<Undernath, Trouble> {
        let mut said = Undernath::default();
        for (child, bound) in self.records("under")? {
            // From the record and not the name: its last segment is the slot, and
            // reading it as the parent builds an index that points at nothing.
            if let Some(parent) = beside(&bound.meta, "parent").and_then(|one| one.parse().ok()) {
                said.add(child, parent);
            }
        }
        Ok(said)
    }

    /// Everything said from one move to another, the last winning per
    /// `(from, to, verb)`, which is the gesture for changing a scope.
    pub fn says(&self) -> Result<Vec<Said>, Trouble> {
        let under = format!("exp/{}/move/", self.tree);
        let mut latest: BTreeMap<(MoveId, String, String), (u32, Digest)> = BTreeMap::new();
        for bound in self.kept.bound().map_err(Trouble::Store)? {
            let Some(rest) = bound.name.strip_prefix(&under) else {
                continue;
            };
            let Some((from, nth)) = rest.split_once("/says/") else {
                continue;
            };
            let (Ok(from), Ok(nth)) = (from.parse::<MoveId>(), nth.parse::<u32>()) else {
                continue;
            };
            let (Some(verb), Some(to)) = (
                beside(&bound.meta, "says").map(str::to_string),
                beside(&bound.meta, "to").map(str::to_string),
            ) else {
                continue;
            };
            match latest.get(&(from, verb.clone(), to.clone())) {
                Some((had, _)) if *had >= nth => {}
                _ => {
                    latest.insert((from, verb, to), (nth, bound.digest));
                }
            }
        }

        let mut said = Vec::new();
        for (_, digest) in latest.into_values() {
            let Some(bytes) = self.kept.get(&digest).map_err(Trouble::Store)? else {
                continue;
            };
            if let Ok(one) = serde_json::from_slice::<Said>(&bytes) {
                said.push(one);
            }
        }
        Ok(said)
    }

    /// What was decided about each commit, going down from a decision so one made
    /// tomorrow comes out abandoned. **A decision with no scope is about where it
    /// hangs**, or *this line is dead* would mark the whole tree.
    pub fn decided(&self) -> Result<BTreeMap<String, Course>, Trouble> {
        let known = self.all()?;
        let under = self.under()?;
        // Whoever spoke last counts, carried through and not left to visit order.
        let mut said: BTreeMap<String, (MoveId, Course)> = BTreeMap::new();
        for (one, (by, course)) in coursed(&known, &under) {
            let Some(reached) = known.get(&one) else {
                continue;
            };
            for cited in &reached.cites {
                if cited.what != "commit" {
                    continue;
                }
                match said.get(&cited.id) {
                    Some((said_by, _)) if *said_by > by => {}
                    _ => {
                        said.insert(cited.id.clone(), (by, course));
                    }
                }
            }
        }
        Ok(said
            .into_iter()
            .map(|(commit, (_, course))| (commit, course))
            .collect())
    }

    /// What was decided about each **move**: the half that never reaches a
    /// commit, since an attempt nobody ran is still abandoned.
    pub fn courses(&self) -> Result<BTreeMap<MoveId, (MoveId, Course)>, Trouble> {
        Ok(coursed(&self.all()?, &self.under()?))
    }

    /// How each question stands. What was withdrawn does not count, which is what
    /// sends a hypothesis back to `open` on its own.
    pub fn standing(&self) -> Result<BTreeMap<MoveId, Standing>, Trouble> {
        let known = self.all()?;
        let under = self.under()?;
        let says = self.says()?;
        let withdrawn = self.withdrawn()?;
        Ok(known
            .iter()
            .filter(|(_, body)| matches!(body.kind, Kind::Question | Kind::Hypothesis))
            .map(|(id, body)| {
                let mine: Vec<&Said> = says
                    .iter()
                    .filter(|one| one.to == *id && !withdrawn.contains(&one.from))
                    .collect();
                (*id, stands(body.kind, &mine, &under))
            })
            .collect())
    }

    /// The moves whose evidence was judged wrong, nothing deleted so a later
    /// `sound` puts it back. The **direct** verdict only, walking **up**: a
    /// finding cites the trial and the attempt above names the commit.
    pub fn withdrawn(&self) -> Result<BTreeSet<MoveId>, Trouble> {
        let judged = crate::journal::Journal::of(self.tree.clone(), self.kept)
            .verdicts()
            .map_err(|why| Trouble::Garbled(why.to_string()))?;
        let known = self.all()?;
        let under = self.under()?;
        let void = |id: &MoveId| {
            known.get(id).is_some_and(|body| {
                body.cites.iter().any(|cited| {
                    cited.what == "commit"
                        && judged.get(&cited.id) == Some(&crate::journal::Verdict::Invalid)
                })
            })
        };
        Ok(known
            .keys()
            .filter(|id| {
                let mut seen = HashSet::new();
                let mut asking = vec![**id];
                while let Some(one) = asking.pop() {
                    if !seen.insert(one) {
                        continue;
                    }
                    if void(&one) {
                        return true;
                    }
                    asking.extend(under.parents_of(one));
                }
                false
            })
            .copied()
            .collect())
    }

    /// The prose behind a citation, or whatever was kept there.
    pub fn read(&self, digest: &Digest) -> Result<Option<Vec<u8>>, Trouble> {
        self.kept.get(digest).map_err(Trouble::Store)
    }

    /// The records under `exp/<tree>/move/<id>/<what>/…`, whole: what an edge
    /// points at is in its meta, which a scan brings back free.
    fn records(&self, what: &str) -> Result<Vec<(MoveId, Record)>, Trouble> {
        let under = format!("exp/{}/move/", self.tree);
        let mark = format!("/{what}/");
        Ok(self
            .kept
            .bound()
            .map_err(Trouble::Store)?
            .into_iter()
            .filter_map(|bound| {
                let rest = bound.name.strip_prefix(&under)?;
                let (id, _) = rest.split_once(&mark)?;
                Some((id.parse().ok()?, bound))
            })
            .collect())
    }

    /// How many slots of one kind are taken under a move.
    fn slots(&self, id: MoveId, what: &str) -> Result<u32, Trouble> {
        let mark = format!("/move/{id}/{what}/");
        Ok(self
            .records(what)?
            .iter()
            .filter(|(which, bound)| *which == id && bound.name.contains(&mark))
            .filter_map(|(_, bound)| bound.name.rsplit('/').next()?.parse::<u32>().ok())
            .max()
            .unwrap_or(0))
    }

    /// Claims a slot for a fact with no body of its own: the name is the data.
    fn bind(
        &self,
        id: MoveId,
        what: &str,
        body: &str,
        meta: &[(&str, &str)],
    ) -> Result<(), Trouble> {
        let digest = self.kept.put(body.as_bytes()).map_err(Trouble::Store)?;
        self.bound(id, what, &digest, meta)
    }

    fn bound(
        &self,
        id: MoveId,
        what: &str,
        digest: &Digest,
        meta: &[(&str, &str)],
    ) -> Result<(), Trouble> {
        let first = self.slots(id, what)? + 1;
        for nth in first..first + PATIENCE {
            let meta: Meta = meta
                .iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect();
            if self
                .kept
                .claim(&self.named(id, what, nth), digest, meta)
                .map_err(Trouble::Store)?
            {
                return Ok(());
            }
        }
        Err(Trouble::Crowded)
    }
}

/// What each move's line was decided to be. Oldest first, so the later decision
/// wins: deciding again is how you change your mind.
fn coursed(
    known: &BTreeMap<MoveId, Move>,
    under: &Undernath,
) -> BTreeMap<MoveId, (MoveId, Course)> {
    let mut said = BTreeMap::new();
    for (id, body) in known {
        let Some(course) = body.course else { continue };
        let scope = abandoning(*id, body, under);
        if scope.is_everything() {
            continue;
        }
        for one in scope.covers(under) {
            said.insert(one, (*id, course));
        }
    }
    said
}

/// What a decision is about: its scope, or where it hangs when it has none —
/// unlike a question, where no scope means everything.
pub(crate) fn abandoning(id: MoveId, body: &Move, under: &Undernath) -> Scope {
    match body.scope.is_everything() {
        true => Scope::of(under.parents_of(id)),
        false => body.scope.clone(),
    }
}

/// How a question stands. The scopes do the work: opposite signs are a
/// contradiction only about situations that touch.
fn stands(kind: Kind, said: &[&Said], under: &Undernath) -> Standing {
    if said.is_empty() {
        return Standing::Open;
    }
    if kind == Kind::Question {
        let answers: Vec<&&Said> = said
            .iter()
            .filter(|one| one.says == Says::Answers)
            .collect();
        return match answers.iter().any(|one| !one.in_part) {
            true => Standing::Answered,
            false if answers.is_empty() => Standing::Open,
            false => Standing::Partly,
        };
    }

    let (yes, no): (Vec<&&Said>, Vec<&&Said>) = said
        .iter()
        .filter(|one| matches!(one.says, Says::Validates | Says::Refutes))
        .partition(|one| one.says == Says::Validates);
    if yes.is_empty() && no.is_empty() {
        return Standing::Open;
    }
    // Dispute is overlap and not presence.
    let disputed = yes
        .iter()
        .any(|a| no.iter().any(|b| a.scope.touches(&b.scope, under)));
    if disputed {
        return Standing::Disputed;
    }
    match (yes.is_empty(), no.is_empty()) {
        (false, true) if yes.iter().any(|one| !one.in_part) => Standing::Validated,
        (false, true) => Standing::PartlyValidated,
        (true, false) if no.iter().any(|one| !one.in_part) => Standing::Refuted,
        (true, false) => Standing::PartlyRefuted,
        // Both signs without touching: the answer depends on where you look.
        _ => Standing::Depends,
    }
}

/// One field of a record, if it is there.
fn beside<'a>(meta: &'a Meta, what: &str) -> Option<&'a str> {
    meta.iter()
        .find(|(said, _)| said == what)
        .map(|(_, value)| value.as_str())
}

#[derive(Debug)]
pub enum Trouble {
    Store(somatize_store::StoreError),
    Garbled(String),
    NoSuchMove { id: MoveId },
    Circular { child: MoveId, parent: MoveId },
    Nonsense { says: Says, from: Kind, to: Kind },
    NotADecision { kind: Kind },
    NameTaken { name: String, by: MoveId },
    NoSuchName { name: String },
    CannotCite { kind: Kind },
    Crowded,
}

impl fmt::Display for Trouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Store(why) => write!(f, "the reasoning could not be reached: {why}"),
            Self::Garbled(why) => write!(f, "something could not be written or read: {why}"),
            Self::NoSuchMove { id } => write!(f, "there is no move {id}"),
            Self::Circular { child, parent } => write!(
                f,
                "hanging {child} under {parent} would make a cycle, and a walk over one does not end"
            ),
            Self::Nonsense { says, from, to } => {
                // No article before `{says}`: `answers` wants `an`, `refutes` `a`.
                let (a, b) = (from.article(), to.article());
                write!(f, "`{says}` from {a} {from} to {b} {to} means nothing")
            }
            Self::NotADecision { kind } => {
                write!(
                    f,
                    "a course is carried by a decision, and this is {} {kind}",
                    kind.article()
                )
            }
            Self::NameTaken { name, by } => write!(
                f,
                "`{name}` already names move {by}. A name is how a move is found again,                  so two of them answering to one word would be a move nobody can reach"
            ),
            Self::NoSuchName { name } => write!(f, "nothing here is called `{name}`"),
            Self::CannotCite { kind } => write!(
                f,
                "{} {kind} is about moves and not about commits or trials: citing belongs \
                 to an attempt or a finding",
                kind.article()
            ),
            Self::Crowded => write!(f, "too many people writing at once"),
        }
    }
}

impl std::error::Error for Trouble {}
