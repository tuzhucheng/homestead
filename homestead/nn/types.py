from typing import Protocol

from shape_extensions import IntTuple, IntVar
from torch import Tensor


class TensorTransform(Protocol):
    def __call__[S: IntTuple](self, x: Tensor[S], /) -> Tensor[S]: ...


Normalization = TensorTransform


class SequenceTransform[D: IntVar](Protocol):
    """A shape-preserving transform on batched sequences of width D."""

    def __call__[B: IntVar, T: IntVar](
        self, x: Tensor[[B, T, D]], /
    ) -> Tensor[[B, T, D]]: ...
