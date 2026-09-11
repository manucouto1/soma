---
title: Overview
description: Three facts, five holes the core provides and fills none of, and three levels none of which knows the one above exists.
---

There are three things to hold, and everything else follows from them.

## Three facts, and they were five

| | says | lives in |
|---|---|---|
| `Graph` | **what** exists, **where** each node runs, **what is remembered** of it and **who** executes it | `soma-core/src/graph/` |
| `Plan` | **when** | `soma-core/src/plan/pipeline.rs` |
| `Catalog` | what implements a node, for whoever has no graph | `soma-fabric/wire/src/catalog.rs` |

For a long time there were five: `Graph` was topology only, and a `Catalog`, a
`Placement` and a `Memory` sat beside it keyed by node id. Each separation had
a reason, and the reasons were sound in isolation. What they never had was a
consumer.

**The orthogonality was declared and never used.** No function anywhere held
one of those tables without the graph beside it; every real consumer took three
or four of the five at once, and every loop over the topology existed to feed a
lookup into one of the side tables. `for id in graph.nodes() { placement.host_of(id) }`
appeared five times in the Python bindings alone, and naming one node meant
hashing its id eight separate times.

**And the split had already cost something.** A slice travelling to another
machine cannot take the whole graph, so the tables were projected onto it **a
field at a time** — and one of those writings forgot `declaration`. A key
computed on the client and again on a worker disagreed in silence, which is
exactly the failure [the declaration](/soma/running/what-is-remembered/#the-key)
exists to prevent, walking in through the door that check does not cover.

So the facts a node carries are now fields of the node. `NodeEntry` holds its
device, its host, its identity and declaration, whether it is frozen, cached or
mapped, the fingerprint it was written against, and what implements it. Reading
one is `graph.entry(&id)`; writing one is `graph.entry_mut(&id)`. Cutting a
slice is `graph.slice(ids)`, which copies **whole entries** — there is no list
of facts left for anybody to project five sixths of.

**One field is still not like the others.** An implementation does not
serialise and does not travel, so it is the one thing `#[serde(skip)]` sits on,
and on the far side of a wire it arrives as `None`. That is right rather than
unfortunate: the worker has its own.

**Which is what `Catalog` survived for.** It is the one place with a real use
for a map from id to implementation — a worker holds implementations and no
graph, and joins them to an arriving slice by id. It lives in the wire, where
that happens, and the core no longer has it.

**`Plan` still says when**, and it deliberately does not carry the device. A
device is inert for the traversal — it changes nothing about who waits for whom
— and crossing a wire is not, so crossing a wire is a named step and a device is
not.

What the graph settles, through what its nodes remember, is the key:

```text
key(root) = H(content)                    ← the only place data is hashed
key(node) = H(identity, declaration, state, keys of its predecessors)
```

The **identity** is in there or two different nodes called `embed` collide in a
shared store. The **declaration** is in there because `Embed(512)` and
`Embed(64)` are one class and one identity — and, before that part existed,
one name, so the second run was handed the first one's answer with no error and
no warning.

## Five holes, provided and never filled

The core defines five traits. It implements none of them, and that is the whole
of its extension model — no plugin system, no registry, no configuration:

| trait | what somebody else supplies |
|---|---|
| `Node` | the work. Yours |
| `Transport` | carrying a slice of a plan somewhere else |
| `Keeper` | hashing a recipe, and keeping what it names |
| `Watcher` | being told what happened |
| `Codec` | writing down what only exists in one process |

A trait is only a trait here when the implementation comes from **someone
else**, and if two real implementors cannot be named today it is a struct
instead. `Codec` earned the promotion late: it came into the core when a third
tenant showed it was not the wire's.

There was a sixth. `Driver` served what a suspended node asked for, and after
eighteen use cases it had no consumer outside its own tests — its own docstring
said it existed to keep the agentic layer out of the core, which is a hole
justifying itself. It was deleted, along with the suspension it existed for: a
node is a function.

What it left behind is worth more than what it was. `Ctx` is the channel
whoever executes hands a node, so anything that wants a value injected puts it
there and **no node signature changes**. See
[the rules it is written under](/soma/model/philosophy/).

## Three levels, and none knows the one above exists

| level | scale | what it is |
|---|---|---|
| the graph | one `forward` | a network |
| the `Trainer` | an afternoon | a training run |
| N training runs | a campaign | **a Python list** |

```mermaid Downward is a call. Upward is only ever a return value — no level is handed a callback into the one above it.
flowchart TB
    L3["N training runs · a campaign<br/>a Python list. No type at all"]
    L2["Trainer · an afternoon<br/>one training run"]
    L1["Graph · one forward<br/>a network"]

    L3 -->|"calls"| L2
    L2 -->|"calls"| L1
    L1 -.->|"what it produced"| L2
    L2 -.->|"a loss, a verdict"| L3
```

The third one has no type, and that is on purpose. A graph earns its keep when
there are dependencies to declare; N runs have none, so `fedavg` is a function
and a federated round is a `for` loop. Making level 3 a graph would have been
the same mistake one level up.

The line between them is what decides where a thing lives. Micro-batches are
level 2 — the batch belongs to the caller, so `torch.chunk` reaches it — while
`.mapped()` is the engine's, because caching item by item has to **name** each
item, and a name comes from its content and not its place.

And nothing is asked of a level below. A pruner answers and the training loop
stops calling; the loop is never handed a callback to run. See
[the rules](/soma/model/philosophy/#rust-core-python-interface) for what that
cost the version before this one.

## Next

[The plan](/soma/running/the-plan/) is where the graph turns into an execution:
what `compile` does, why it decomposes rather than flattens, and what
`distribute` adds afterwards.
