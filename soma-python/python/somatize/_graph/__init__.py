"""A graph as a Python object: the class, the expression it is written as, and
what can be said about one without running it.

`Graph` is almost all Rust; what lives here is what cannot be — walking an
expression of Python objects, drawing one, and cutting one into the passes a
training run makes of it.
"""

from somatize._graph.dsl import Node
from somatize._graph.structure import Graph

__all__ = ["Graph", "Node"]
