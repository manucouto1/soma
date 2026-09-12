"""Writes down what a graph is, at one commit, without running any of it.

This runs inside a worktree against whatever soma that checkout imports, and it
holds a graph; nothing else in `soma-tree` does. What it writes is the contract,
so a field is added here before it is read anywhere else.

Nothing is decided here — `somatize.foreseen` owns the model — except the
**environment**, which no commit pins: identical code names its nodes the same
against torch 2.3 and 2.6.
"""

import argparse
import contextlib
import importlib
import io
import json
import os
import pathlib
import sys
import tempfile


def fingerprint(implementation):
    """The digest of the code that implements it, or `None`.

    soma computes it only for what is `.cached()`; here every node is worth
    one, since a node nobody caches is still a node somebody edited.
    """
    from somatize._identity.fingerprint import digest

    try:
        return digest(type(implementation))
    except Exception:
        # No source to read is a fact and not a failure.
        return None


def reaches(implementation):
    """The files a node is made of, and where the count stops.

    `written_where` shows one class, but a network is often four modules joined
    in an `__init__` and `inspect.getsourcefile` knows one of them.

    Not a second model of what depends on what: soma's fingerprint already walks
    that closure, and `fingerprint.bill` is the same walk said out loud.

    Two lists: `files`, what can be opened, grouped by file since that is what
    gets edited; and `stops`, where the walk halts, which have no file to offer.
    No source in either — forty commits of content is nearly all of the answer
    and none of it read.
    """
    from somatize._identity.fingerprint import bill

    try:
        billed = bill(type(implementation))
    except Exception:
        # A class with no source to read has no walk to talk about.
        return None

    files, stops = {}, []
    for one in billed:
        if one["kind"] != "yours" or not one["file"]:
            if one["kind"] in ("installed", "module"):
                stops.append(
                    {
                        "called": one["called"],
                        "module": one["module"],
                        "kind": one["kind"],
                        "version": one["version"],
                    }
                )
            continue
        # Relative: the absolute one is a worktree gone half an hour later.
        where = os.path.relpath(one["file"], os.getcwd())
        files.setdefault(where, []).append(
            {"called": one["called"], "line": one["line"], "lines": one["lines"]}
        )

    return {
        "files": [
            {"file": where, "defs": sorted(defs, key=lambda one: one["line"])}
            for where, defs in sorted(files.items())
        ],
        "stops": stops,
    }


#: Past this a class is a file to open, so only a name and a line are kept.
MOST = 8000


def written_where(implementation):
    """The source of the class behind a node, and where it lives.

    The class and not the module: the file may hold four of them. Read here
    because this is the only place the object exists — a snapshot is
    read back long after the process that made it is gone, and a checkout of
    that commit may no longer be on disk.
    """
    import inspect

    try:
        at = inspect.getsourcefile(type(implementation))
        source, line = inspect.getsourcelines(type(implementation))
    except (OSError, TypeError):
        # A class from a cell or `exec` has no source: said as an absence.
        return None

    text = "".join(source)
    return {
        # Relative: an absolute path is a worktree that will not exist.
        "file": os.path.relpath(at, os.getcwd()) if at else None,
        "line": line,
        "source": text if len(text) <= MOST else None,
        "lines": len(source),
    }


#: How far inside a node to go. Two reaches `router.gru` and stops, since below
#: are torch's own pieces and fourteen boxes is a drawing nobody reads.
DEEP = 2


def parts_of(implementation, deep=DEEP):
    """What a node is made of, read without running anything.

    `somatize.torch.architecture` answers better and **runs the graph** to do
    it; nothing is run here, so this is what `__init__` built.

    What comes out is what a node hides: `Pure` is a box with a router inside,
    and drawing the box while keeping quiet about it draws the wrapper.
    """
    try:
        import torch
    except ImportError:
        # A graph without torch has no modules inside, which is not a failure.
        return []

    said = []

    def walk(holder, prefix, left):
        if left <= 0:
            return
        children = (
            holder.named_children()
            if isinstance(holder, torch.nn.Module)
            else [
                (who, what)
                for who, what in vars(holder).items()
                if isinstance(what, torch.nn.Module)
            ]
        )
        for who, what in children:
            path = f"{prefix}{who}"
            kind = type(what)
            where = None
            # Source only for what somebody here wrote: torch's name is enough.
            if not kind.__module__.startswith("torch."):
                where = written_where(what)
            said.append(
                {
                    "path": path,
                    "kind": kind.__name__,
                    "module": kind.__module__,
                    **(where or {"file": None, "line": 0, "source": None, "lines": 0}),
                }
            )
            walk(what, f"{path}.", left - 1)

    walk(implementation, "", deep)
    return said


def environment():
    """The versions this graph was actually built against.

    Not the whole `pip list`: what `sys.modules` holds after `build()`, so
    installing something unrelated does not move it.

    The axis git does not cover — a checkout pins its code and not the
    interpreter — and deliberately not in the key a snapshot is remembered
    under, so an old probe and a new one disagree out loud.
    """
    import importlib.metadata as about

    said = {"python": ".".join(str(n) for n in sys.version_info[:3])}
    known = about.packages_distributions()
    wanted = {top.split(".")[0] for top in sys.modules}
    for module in wanted:
        for distribution in known.get(module, ()):
            try:
                said[distribution] = about.version(distribution)
            except about.PackageNotFoundError:
                pass
    # The engine itself, which an editable install leaves out of that map.
    try:
        said["somatize"] = about.version("somatize")
    except about.PackageNotFoundError:
        pass
    return dict(sorted(said.items()))


def built_by(where):
    """The `module:function` the config named, imported and called."""
    return declares(where)()


def declares(where):
    """The function itself, before calling it.

    Apart from `built_by` because the topology — the `>>` and the `|` — is in
    its body, and that is the one part no class says.
    """
    module, _, name = where.partition(":")
    if not module or not name:
        raise SystemExit(f"`build` should read `module:function`, and read `{where}`")
    return getattr(importlib.import_module(module), name)


def declaring(where):
    """The code that declares the graph, with its file and its line.

    A function from a cell has no source to read, which it says rather than
    breaking the rest.
    """
    import inspect

    try:
        made = declares(where)
        source, line = inspect.getsourcelines(made)
        return {
            "file": os.path.relpath(inspect.getsourcefile(made)),
            "line": line,
            "lines": len(source),
            "source": "".join(source),
        }
    except (OSError, TypeError, ValueError, SystemExit):
        return None


def architecture(graph):
    """The orthogonal facts of a graph, apart from what each node computes.

    What each node computes is one axis; where it runs, what is kept and in
    what order are others, and a drawing that shows only the first leaves them
    out.

    In separate keys and not merged per node: three facts do not fit in one
    colour, and a precedence among them hides two of the three.
    """
    return {
        "identities": graph.identities(),
        "hosts": graph.hosts(),
        "devices": graph.devices(),
        "cached": sorted(graph.cached()),
        "frozen": sorted(graph.frozen()),
        "roots": sorted(graph.roots()),
        "leaves": sorted(graph.leaves()),
        # The order they would run in, which is the *when*: it stops coinciding
        # with *what feeds what* as soon as a graph is not series-parallel.
        "order": list(graph.topological_sort()),
    }


def seen(graph, store, given):
    """This graph, as data: soma's own snapshot plus what only we look at.

    Everything but `environment` comes from `foreseen.snapshot`, so if what a
    name is made of changes again it changes there and this keeps working.

    A fingerprint is written for **every** node first: soma computes them only
    for what is `.cached()`, and a node nobody caches is still one somebody edited.
    """
    from somatize import foreseen

    code = {}
    inside = {}
    reached = {}
    for node_id in graph.nodes():
        implementation = graph.implementation(node_id)
        if said := fingerprint(implementation):
            graph.written_as(node_id, said)
        if where := written_where(implementation):
            code[node_id] = where
        if parts := parts_of(implementation):
            inside[node_id] = parts
        if made := reaches(implementation):
            reached[node_id] = made

    return {
        "snapshot": foreseen.snapshot(graph, given, store=store),
        "code": code,
        "inside": inside,
        "reaches": reached,
        "architecture": architecture(graph),
        "mapped": sorted(graph.mapped_nodes()),
        # Empty against a scratch directory, and honestly so.
        "unneeded": sorted(foreseen.unneeded(graph, given, store=store)),
    }


def compared(before, after):
    """What the edit did, as `{node: [finding, ...]}`.

    `foreseen.changes` decides all of it, the declaration included. Folding the
    declaration into the fingerprint would now be a lie: a name that moved is a
    cache that misses, and nothing stale is served.

    Only the reading is added: a declaration's before and after, as typed.
    """
    from somatize import foreseen

    found = foreseen.changes(before["snapshot"], after["snapshot"])
    # Both sides or nothing: an absent declaration is not "it takes no
    # arguments", and saying so would invent an answer out of a silence.
    said = (before["snapshot"].get("declared", {}), after["snapshot"].get("declared", {}))
    moved = {
        node: [was, is_]
        for node, was in said[0].items()
        if (is_ := said[1].get(node)) is not None and was != is_
    }
    return {"findings": found, "declared": moved}


def checked(build, node, given, store):
    """Whether an edit survives four questions, from the cheapest to the dearest.

    Each can only be asked once the one before passed, so the first failure is
    the answer and the rest say why they were not run.

    Three things come back: a line per question, **diagnostics** with a line and
    column for an editor to underline, and everything the code **printed** —
    swallowing that would ask people to debug a `forward` blind.
    """
    said, marks = [], []
    printed = io.StringIO()

    module, _, _ = build.partition(":")
    at = pathlib.Path(module.replace(".", "/") + ".py")

    # 1. It parses. Free, and catches a typo without importing anything.
    try:
        compile(at.read_text(), str(at), "exec")
        said.append({"what": "syntax", "ok": True, "said": "it compiles"})
    except SyntaxError as why:
        marks.append(
            {
                "line": why.lineno or 1,
                "col": why.offset or 1,
                "severity": "error",
                "message": f"{type(why).__name__}: {why.msg}",
                "from": "syntax",
            }
        )
        said.append({"what": "syntax", "ok": False, "said": f"{type(why).__name__}: {why.msg}"})
        return {"checks": said, "diagnostics": marks, "output": ""}

    # 2. Whatever linter is on the machine. Found, never installed.
    lint, complaints = linted(at)
    said.append(lint)
    marks.extend(complaints)

    # 3. The graph still builds: catches a rename that left `build()` calling
    #    the old name, which no linter sees.
    graph = None
    with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
        try:
            graph = built_by(build)
            said.append(
                {
                    "what": "the graph builds",
                    "ok": True,
                    "said": f"{len(graph.nodes())} nodes: {' · '.join(graph.nodes())}",
                }
            )
        except Exception as why:
            said.append(
                {
                    "what": "the graph builds",
                    "ok": False,
                    "said": f"{type(why).__name__}: {why}",
                }
            )
            marks.extend(marked(inside(why, at.name), f"{type(why).__name__}: {why}", "build"))

    if graph is None:
        return {"checks": said, "diagnostics": marks, "output": printed.getvalue()}

    # 4. The node against the real value its predecessors left in the store.
    with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
        ran_it = ran(graph, node, given, store)
    said.append(ran_it)
    if not ran_it.get("ok", True):
        marks.extend(marked(ran_it.get("at"), ran_it["said"], "execution"))

    return {"checks": said, "diagnostics": marks, "output": printed.getvalue()}


def inside(why, only):
    """The line the traceback last passed through in the file being checked.

    None of soma, the engine or Python's machinery is anybody's edit, so only a
    frame in the file under the cursor can be underlined.
    """
    import traceback

    # Only frames in that file: without the filter somebody else's library wins,
    # which is how this first reported line 151 of a file with 25.
    if only is None:
        return None
    line = None
    for frame in traceback.extract_tb(why.__traceback__):
        if pathlib.Path(frame.filename).name == only:
            line = frame.lineno
    return line


def marked(line, message, whence):
    """One underline, or nothing when there is nowhere to put it."""
    return (
        [{"line": line, "col": 1, "severity": "error", "message": message, "from": whence}]
        if line
        else []
    )


def beside_the_interpreter(name):
    """A tool installed into this environment, or on the path, or nowhere.

    Beside the interpreter first: `.venv/bin` is not on a spawned subprocess's
    `PATH`, and the system's linter is the wrong answer about this project.
    """
    import shutil

    mine = pathlib.Path(sys.executable).parent / name
    return str(mine) if mine.exists() else shutil.which(name)


def linted(at):
    """`ruff`, then `pyflakes`, then nothing — whatever is already here.

    Never installed, only found: reaching for the network would fail on a
    machine without one and blame the code for it.
    """
    import subprocess

    found = beside_the_interpreter("ruff")
    if found:
        done = subprocess.run(
            [found, "check", "--no-cache", "--output-format", "json", str(at)],
            capture_output=True,
            text=True,
        )
        try:
            complaints = json.loads(done.stdout or "[]")
        except json.JSONDecodeError:
            complaints = []
        marks = [
            {
                "line": one["location"]["row"],
                "col": one["location"]["column"],
                "severity": "warning",
                "message": f"{one.get('code') or ''} {one['message']}".strip(),
                "from": "ruff",
            }
            for one in complaints
        ]
        return {
            "what": "ruff",
            "ok": not marks,
            "said": f"{len(marks)} complaint(s)" if marks else "no complaints",
        }, marks

    found = beside_the_interpreter("pyflakes")
    if found:
        done = subprocess.run([found, str(at)], capture_output=True, text=True)
        return {
            "what": "pyflakes",
            "ok": done.returncode == 0,
            "said": shortened((done.stdout + done.stderr).strip() or "no complaints", 400),
        }, []

    return {
        "what": "lint",
        "ok": True,
        "skipped": True,
        "said": "neither ruff nor pyflakes on this machine",
    }, []


def prettified(source):
    """`ruff format` over one class, or the same text back.

    Refused rather than half-done: something that looks formatted and is not
    is worse than a button saying it cannot.
    """
    import subprocess

    found = beside_the_interpreter("ruff")
    if not found:
        return {"ok": False, "said": "there is no ruff on this machine", "source": source}
    done = subprocess.run(
        [found, "format", "--no-cache", "-"], input=source, capture_output=True, text=True
    )
    if done.returncode != 0:
        return {"ok": False, "said": done.stderr.strip(), "source": source}
    return {"ok": True, "said": "formateado", "source": done.stdout}


def ran(graph, node, given, store):
    """This node, alone, on what its predecessors actually left in the store.

    Not invented data: a `.cached()` predecessor's answer is already on disk
    under its recipe's name. When it is not there this says so — a green light
    from a fabricated tensor is worse than no light.
    """
    from somatize import Store, foreseen

    what = {"what": "it runs on real data", "ok": True}
    if store is None:
        return {**what, "skipped": True, "said": "without --store there is nothing kept to hand it"}

    shape = foreseen.snapshot(graph, given, store=store)["shape"]
    if node not in shape:
        return {**what, "ok": False, "said": f"`{node}` is not in the graph it just built"}
    feeding = shape[node][2]

    kept = Store(store)
    names = foreseen.names(graph, given, store=store)
    values = {}
    for one in feeding:
        if one not in names:
            return {**what, "skipped": True, "said": f"`{one}` cannot be named in advance"}
        if (had := kept.recall(f"value:{names[one]}")) is None:
            return {
                **what,
                "skipped": True,
                "said": f"nothing kept for `{one}`: run the graph with --store once",
            }
        values[one] = had

    # The engine's fan-in rule: several arrive as a map keyed by their producer.
    if not feeding:
        arriving = given
    elif len(feeding) == 1:
        arriving = values[feeding[0]]
    else:
        arriving = values

    # Called directly and not through a graph of one: the engine replaces what a
    # node raises, and a check that cannot point at the line is half a check.
    from somatize import Ctx

    try:
        out = graph.implementation(node).forward(arriving, Ctx())
    except Exception as why:
        # Resolved here: an exception does not survive a JSON dump.
        return {
            **what,
            "ok": False,
            "said": f"{type(why).__name__}: {why}",
            "at": inside(why, module_of(graph, node)),
        }
    return {**what, "said": f"returned {type(out).__name__}: {shortened(repr(out))}"}


def module_of(graph, node):
    """The file the node's class lives in, so only its frames are underlined."""
    import inspect

    try:
        return pathlib.Path(inspect.getsourcefile(type(graph.implementation(node)))).name
    except (OSError, TypeError):
        return None


def shortened(text, most=160):
    return text if len(text) <= most else text[:most] + "…"


def main():
    parsing = argparse.ArgumentParser(description=__doc__)
    parsing.add_argument("--compare", help="a file: snapshots by commit, and pairs")
    parsing.add_argument("--check", help="a node id: does this checkout survive it")
    parsing.add_argument("--format", action="store_true", help="prettify stdin and stop")
    parsing.add_argument("--build", help="module:function")
    parsing.add_argument("--commit", default="", help="what this checkout is")
    parsing.add_argument("--store", default=None, help="a real store, if there is one")
    parsing.add_argument("--input", default=None, help="a JSON file: the real input")
    said = parsing.parse_args()

    # Comparing needs no checkout: every pair in one call, since nine
    # interpreters would be the slowest part of a walk of ten.
    if said.compare:
        # Pairs and not a list read two at a time: a step is an edge, and adjacent
        # entries of three branches are three different lines.
        asked = json.loads(pathlib.Path(said.compare).read_text())
        taken = asked["snapshots"]
        json.dump(
            [compared(taken[older], taken[newer]) for older, newer in asked["pairs"]],
            sys.stdout,
        )
        return
    if not said.build:
        raise SystemExit("one of --build or --compare")

    # Never a `.pyc`: Python validates bytecode by mtime and size, and `git
    # checkout` stamps mtime with *now*, so two checkouts a second apart of a
    # same-length edit leave the old bytecode looking valid.
    sys.dont_write_bytecode = True
    sys.path.insert(0, "")

    if said.format:
        json.dump(prettified(sys.stdin.read()), sys.stdout)
        return

    if said.check:
        given = None
        if said.input is not None:
            given = json.loads(pathlib.Path(said.input).read_text())
        json.dump(checked(said.build, said.check, given, said.store), sys.stdout)
        return

    graph = built_by(said.build)

    # The root is the one node named by content. Without an input it hashes
    # `Null`: comparable on both sides, but matching nothing a run produced.
    given = None
    if said.input is not None:
        with open(said.input) as file:
            given = json.load(file)

    # A store is needed to name anything: the core takes its hash from a keeper.
    # An empty one names the same, it just cannot say which names are there.
    with tempfile.TemporaryDirectory() as scratch:
        about = seen(graph, said.store or scratch, given)

    json.dump(
        {
            "commit": said.commit,
            "built_from": said.build,
            "declaring": declaring(said.build),
            "environment": environment(),
            "input": "sentinel" if said.input is None else said.input,
            **about,
        },
        sys.stdout,
    )


if __name__ == "__main__":
    main()
