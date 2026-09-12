"""A node in a separate module, to test what cloudpickle does not send by itself.

Here and not in `test_remote.py`, which registers itself by value on import.
Importable from the tests and not from the worker, whose cwd is `python/`.
"""

from somatize import Node


class Greet(Node):
    def forward(self, x, ctx):
        return f"hello, {x}"
