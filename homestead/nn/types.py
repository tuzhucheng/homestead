from typing import Protocol

from shape_extensions import IntTuple
from torch import Tensor


class TensorTransform(Protocol):
    def __call__[S: IntTuple](self, x: Tensor[S], /) -> Tensor[S]: ...


Normalization = TensorTransform
