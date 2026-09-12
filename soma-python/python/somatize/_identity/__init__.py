"""What a node says about itself, digested: what it was built with, and which
version of the code it is.

Nothing is re-exported here on purpose. Both modules answer `digest(...)` and
they are not the same question — one goes into a key and the other never does —
so whoever asks says which: `declaration.digest` or `fingerprint.digest`.
"""
