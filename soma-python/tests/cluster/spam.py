"""The domain: real messages, and the three nodes that classify them.

The SMS Spam Collection, 5,574 messages with 747 spam. Real and not generated
because the 13% imbalance means "always ham" already scores 87%.

    Clean          plain Python — runs on a 193 MB worker with no torch in it
      >> Embed     torch — runs on the machine that has it, and trains there
      >> Classify  torch — runs where the loop is

Only this module travels; the dataset reaches a worker as a graph's input.
"""

from __future__ import annotations

from somatize import Node

NAME = "ucirvine/sms_spam"

VOCAB = 4096
"""How many buckets a word can hash into, `0` reserved for padding. Small on
purpose: an embedding table is `VOCAB x dim` and this one crosses a wire on every
configuration a study tries."""

WIDTH = 32
"""How many words of a message are kept. Cutting to a fixed width is what makes a
batch a **rectangle**, and a batch that is not one cannot be the seam of a
`Split`: what comes back the other way is `dL/da`, and a ragged thing has no
shape to have a gradient of."""


class Clean(Node):
    """Rows in, a rectangle of token ids out, and not one line of torch: this runs on a
    193 MB worker. What arrives is a `Frame`, and `column` hands over plain Python.
    """

    def __init__(self, width=WIDTH):
        self.width = width

    def forward(self, frame, ctx):
        return [_padded(_ids(one), self.width) for one in frame.column("sms")]


class Embed(Node):
    """Ids in, one vector per message out, averaged over the words the message really
    has. The only node here that learns and does not run where the loop is.
    """

    def __init__(self, dim=16, vocab=VOCAB):
        import torch

        self.table = torch.nn.Embedding(vocab, dim, padding_idx=0)

    def forward(self, x, ctx):
        import torch

        from somatize import Opaque

        landed = x if torch.is_tensor(x) else torch.tensor(x)
        ids = landed.long()
        said = self.table(ids)
        # `clamp(min=1)` for a message cleaned to nothing: one `NaN` is the batch.
        kept = (ids != 0).unsqueeze(-1).to(said.dtype)
        return Opaque((said * kept).sum(1) / kept.sum(1).clamp(min=1.0))

    def parameters(self):
        return list(self.table.parameters())


class Classify(Node):
    """A vector in, a class out. Plain torch, and it runs where the loop is."""

    def __init__(self, dim=16, classes=2):
        import torch

        self.lin = torch.nn.Linear(dim, classes)

    def forward(self, x, ctx):
        import torch

        from somatize import Opaque

        landed = x if torch.is_tensor(x) else torch.tensor(x, dtype=torch.float32)
        return Opaque(self.lin(landed))

    def parameters(self):
        return list(self.lin.parameters())


def _ids(text):
    """A message as bucket numbers, none zero. `crc32` and not `hash`: Python salts
    `hash` per process, so the same word would be a different id on every worker.
    """
    import re
    import zlib

    words = re.findall(r"[a-z0-9']+", text.lower())
    return [1 + zlib.crc32(word.encode()) % (VOCAB - 1) for word in words]


def _padded(ids, width):
    """Cut to `width`, and filled with the padding id when it is short."""
    return (ids + [0] * width)[:width]


def messages(how_many=1600):
    """`(texts, labels)` — the first `how_many`, shuffled, spam as 1. It raises rather
    than skipping: imported where `pytest.skip` comes out as a crash.
    """
    from datasets import load_dataset

    whole = load_dataset(NAME, split="train")
    # Seeded, or two trials differ by their data as well as their configuration.
    shuffled = whole.shuffle(seed=0).select(range(min(how_many, len(whole))))
    return list(shuffled["sms"]), list(shuffled["label"])


IN_STORE = "sms/train"
"""The name the dataset is bound under, in the directory every machine shares."""


def stored(store, texts, labels, name=IN_STORE):
    """The messages, written once as parquet into the shared store by whoever sets the
    study up — not fetched by each machine.
    """
    import pyarrow
    import pyarrow.parquet

    sink = pyarrow.BufferOutputStream()
    pyarrow.parquet.write_table(pyarrow.table({"sms": texts, "label": labels}), sink)
    store.bind(name, store.put(sink.getvalue().to_pybytes()))


def batches(store, size=64, name=IN_STORE):
    """`(span, target)` pairs, as a `Trainer` takes them: the input is a coordinate, so
    a cache weighs two numbers instead of a batch. The labels are the caller's.
    """
    import torch

    from somatize.data import Parquet

    source, at, out = Parquet(store, name), 0, []
    while True:
        frame = source.forward({"at": at, "take": size}, None)
        if not frame.rows:
            return out
        out.append(
            (
                {"at": at, "take": size},
                torch.tensor(frame.column("label"), dtype=torch.long),
            )
        )
        at += size
