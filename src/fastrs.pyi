from typing import Any, Literal, SupportsInt, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["GF", "GF2m", "ReedSolomon", "get_num_threads", "precompile", "set_num_threads"]
__version__: str

class GF2m:
    degree: int
    order: int
    characteristic: int
    irreducible_poly: int
    primitive_element: int | None
    name: str
    def __init__(self, degree: int, irreducible_poly: int, primitive_element: int | None) -> None: ...
    def __call__(self, array: ArrayLike) -> NDArray[np.uint8]: ...
    def Random(
        self, shape: int | tuple[int, ...] = (), seed: int | np.random.Generator | None = None
    ) -> NDArray[np.uint8]: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

def GF(
    order: int,
    irreducible_poly: SupportsInt | None = None,
    primitive_element: SupportsInt | None = None,
) -> GF2m: ...

class ReedSolomon:
    parallel: bool | None
    def __init__(
        self,
        n: int,
        k: int | None = None,
        d: int | None = None,
        field: GF2m | Any | None = None,  # a GF() field or a galois.GF(2**m) class
        alpha: SupportsInt | None = None,
        c: int = 1,
        systematic: bool = True,
        *,
        parallel: bool | None = None,
    ) -> None: ...
    def __reduce__(self) -> tuple[Any, ...]: ...
    def encode(
        self, message: ArrayLike, output: Literal["codeword", "parity"] = "codeword"
    ) -> NDArray[np.uint8]: ...
    def detect(self, codeword: ArrayLike) -> bool | NDArray[np.bool_]: ...  # bool for a 1-D word
    @overload
    def decode(
        self,
        codeword: ArrayLike,
        erasures: ArrayLike | None = None,
        output: Literal["message", "codeword"] = "message",
        errors: Literal[False] = False,
    ) -> NDArray[np.uint8]: ...
    @overload
    def decode(
        self,
        codeword: ArrayLike,
        erasures: ArrayLike | None = None,
        output: Literal["message", "codeword"] = "message",
        *,
        errors: Literal[True],
    ) -> tuple[NDArray[np.uint8], int | NDArray[np.int64]]: ...
    @overload
    def decode(
        self,
        codeword: ArrayLike,
        erasures: ArrayLike | None = None,
        output: Literal["message", "codeword"] = "message",
        errors: bool = False,
    ) -> NDArray[np.uint8] | tuple[NDArray[np.uint8], int | NDArray[np.int64]]: ...
    @property
    def field(self) -> GF2m | Any: ...
    @property
    def n(self) -> int: ...
    @property
    def k(self) -> int: ...
    @property
    def d(self) -> int: ...
    @property
    def t(self) -> int: ...
    @property
    def c(self) -> int: ...
    @property
    def alpha(self) -> Any: ...
    @property
    def roots(self) -> NDArray[np.uint8]: ...
    @property
    def generator_poly(self) -> Any: ...  # ndarray, or a galois.Poly for galois fields
    @property
    def parity_check_poly(self) -> Any: ...
    @property
    def G(self) -> NDArray[np.uint8]: ...
    @property
    def H(self) -> NDArray[np.uint8]: ...
    @property
    def is_primitive(self) -> bool: ...
    @property
    def is_narrow_sense(self) -> bool: ...
    @property
    def is_systematic(self) -> bool: ...

def get_num_threads() -> int: ...
def set_num_threads(n: int | None) -> None: ...
def precompile() -> None: ...
