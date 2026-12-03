"""
fastrs -- a fast Reed-Solomon codec in Python + Numba that mirrors ``galois.ReedSolomon``.

    >>> from fastrs import ReedSolomon
    >>> rs = ReedSolomon(255, 223)            # same arguments as galois.ReedSolomon
    >>> c = rs.encode(m)                      # m: (223,) or (N, 223) array of symbols
    >>> m_hat, n_err = rs.decode(c, errors=True)

Supported alphabets are GF(2^m) for 2 <= m <= 8; GF(2^6), GF(2^7) and GF(2^8) are the ones the
code is tuned for. Any ``c`` (first consecutive root) is supported. Shortened codes, non-systematic
codes and errors-and-erasures decoding behave exactly as they do in galois, and so does every
failure: an uncorrectable word comes back untouched with an error count of -1, and a word that
galois mis-corrects is mis-corrected to the same codeword here.

The module needs only NumPy and Numba. galois is *not* imported, but a ``galois.GF(2**m)`` class
may be passed as ``field``; results are then arrays (and polynomials) of galois' types.

Kernels are compiled on first use and cached on disk; :func:`precompile` does it ahead of time.
They release the GIL, and large batches are spread over threads (:func:`set_num_threads`).

Differences from galois, all deliberate:

* Without a galois ``field``, arrays come back as plain ``numpy.uint8`` arrays, ``alpha`` as an
  ``int``, and ``generator_poly`` / ``parity_check_poly`` as coefficient arrays (highest degree
  first, i.e. what ``galois.Poly.coeffs`` holds).
* Inputs are validated strictly. galois' ``decode`` silently casts floats and wraps out-of-range
  integers to ``uint8``; here both raise.
* ``alpha`` must really be a primitive ``n``-th root of unity, and ``k`` must be at least 1.
  galois accepts some invalid values and then misbehaves.
"""

from __future__ import annotations

import collections
import math
import operator
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

__all__ = ["GF", "GF2m", "ReedSolomon", "get_num_threads", "precompile", "set_num_threads"]
__version__ = "1.0.0"

# ======================================================================================
# Field description and tables
# ======================================================================================

# galois.matlab_primitive_poly(2, m): the field galois.ReedSolomon builds when `field` is None.
_MATLAB_POLY = {2: 0x7, 3: 0xB, 4: 0x13, 5: 0x25, 6: 0x43, 7: 0x89, 8: 0x11D}
# The Conway polynomials galois.GF(2**m) uses by default.
_CONWAY_POLY = {2: 0x7, 3: 0xB, 4: 0x13, 5: 0x25, 6: 0x5B, 7: 0x83, 8: 0x11D}

_FIELD_CACHE: dict = {}


def _poly_str(coeffs) -> str:
    """Formats descending coefficients the way galois prints a polynomial."""
    deg = len(coeffs) - 1
    terms = []
    for i, cf in enumerate(coeffs):
        cf = int(cf)
        if cf == 0:
            continue
        e = deg - i
        if e == 0:
            terms.append(str(cf))
        else:
            terms.append(("" if cf == 1 else str(cf)) + ("x" if e == 1 else f"x^{e}"))
    return " + ".join(terms) if terms else "0"


def _int_poly_str(poly: int) -> str:
    return _poly_str([(poly >> i) & 1 for i in range(poly.bit_length() - 1, -1, -1)])


class GF2m:
    """
    The finite field GF(2^m), 2 <= m <= 8, together with the lookup tables the codec uses.

    Build one with :func:`GF`.  Elements are the integers ``0 .. 2^m - 1`` (bit ``i`` is the
    coefficient of ``x^i``), exactly as in galois.
    """

    def __init__(self, degree: int, irreducible_poly: int, primitive_element: int | None):
        m = degree
        q = 1 << m
        poly = irreducible_poly
        if poly.bit_length() != m + 1:
            raise ValueError(f"Argument 'irreducible_poly' must have degree {m}, not {poly.bit_length() - 1}.")

        def times(a: int, b: int) -> int:
            r = 0
            while b:
                if b & 1:
                    r ^= a
                b >>= 1
                a <<= 1
                if a >> m:
                    a ^= poly
            return r

        def powers(g: int):
            """[g^0, g^1, ..., g^(q-2)] if g generates the multiplicative group, else None."""
            seq = [1]
            x = g
            while x not in (0, 1) and len(seq) < q - 1:
                seq.append(x)
                x = times(x, g)
            return seq if (x == 1 and len(seq) == q - 1) else None

        if primitive_element is None:
            # galois picks the smallest primitive element. A generator of order q - 1 exists
            # if and only if the polynomial is irreducible, so this doubles as that check.
            seq = None
            for g in range(2, q):
                seq = powers(g)
                if seq is not None:
                    primitive_element = g
                    break
            if seq is None:
                raise ValueError(f"Argument 'irreducible_poly' {_int_poly_str(poly)} is not irreducible over GF(2).")
        else:
            if not 0 < primitive_element < q:
                raise ValueError(f"Argument 'primitive_element' must be in [1, {q}), not {primitive_element}.")
            seq = powers(primitive_element)
            if seq is None:
                raise ValueError(
                    f"Argument 'primitive_element' {primitive_element} does not generate the multiplicative group "
                    f"of GF(2^{m}) modulo {_int_poly_str(poly)} (or that polynomial is not irreducible)."
                )

        self.degree = m
        self.order = q
        self.characteristic = 2
        self.irreducible_poly = poly
        self.primitive_element = primitive_element
        self.name = f"GF(2^{m})"

        exp = np.array(seq, dtype=np.int64)  # exp[i] = g^i, 0 <= i < q - 1
        log = np.full(256, -1, dtype=np.int64)
        log[exp] = np.arange(q - 1)
        nz = np.arange(1, q)
        mul = np.zeros((256, 256), dtype=np.uint8)
        mul[1:q, 1:q] = exp[(log[nz][:, None] + log[nz][None, :]) % (q - 1)]
        inv = np.zeros(256, dtype=np.uint8)
        inv[1:q] = exp[(-log[nz]) % (q - 1)]
        # qs[c] is one solution y of y^2 + y = c (the other is y ^ 1), or -1 when there is none.
        qs = np.full(256, -1, dtype=np.int16)
        ys = np.arange(q - 1, -1, -1)
        qs[mul[ys, ys] ^ ys] = ys
        self._exp, self._log, self._mul, self._inv, self._qs = exp, log, mul, inv, qs

    # -- conveniences, in the spirit of a galois FieldArray class ---------------------------
    def __call__(self, array) -> np.ndarray:
        """Validates ``array`` and returns it as a ``uint8`` array of field elements."""
        a = np.asarray(array)
        if a.dtype.kind not in "iu":
            raise TypeError(f"{self.name} arrays must have integer dtypes, not {a.dtype}.")
        if a.size and (int(a.min()) < 0 or int(a.max()) >= self.order):
            raise ValueError(f"{self.name} arrays must have elements in `0 <= x < {self.order}`.")
        return a.astype(np.uint8)

    def Random(self, shape=(), seed=None) -> np.ndarray:
        """Uniformly random field elements as a ``uint8`` array."""
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        return rng.integers(0, self.order, shape, dtype=np.uint8)

    def __repr__(self) -> str:
        return (
            f"<fastrs.GF(2^{self.degree}, primitive_element={self.primitive_element}, "
            f"irreducible_poly='{_int_poly_str(self.irreducible_poly)}')>"
        )

    def __eq__(self, other) -> bool:
        return isinstance(other, GF2m) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __reduce__(self):
        return GF, (self.order, self.irreducible_poly, self.primitive_element)

    def _key(self):
        return (self.degree, self.irreducible_poly, self.primitive_element)


def GF(order: int, irreducible_poly=None, primitive_element=None) -> GF2m:
    """
    Returns GF(2^m) for ``order = 2^m``, 4 <= order <= 256 (tables are cached and shared).

    The defaults follow ``galois.GF(order)``: the Conway polynomial and the smallest primitive
    element.  Note that ``ReedSolomon(n, k)`` without a ``field`` uses MATLAB's default primitive
    polynomial instead, again like galois, which is a different field for GF(2^6) and GF(2^7).

    ``irreducible_poly`` and ``primitive_element`` are integers (bit ``i`` = coefficient of
    ``x^i``), or anything ``int()`` accepts, e.g. a ``galois.Poly`` or a galois field element.
    """
    order = operator.index(order)
    m = order.bit_length() - 1
    if order != 1 << m or not 2 <= m <= 8:
        raise ValueError(f"Only GF(2^m) with 2 <= m <= 8 is supported, not order {order}.")
    poly = _CONWAY_POLY[m] if irreducible_poly is None else int(irreducible_poly)
    prim = None if primitive_element is None else int(primitive_element)
    key = (m, poly, prim)
    field = _FIELD_CACHE.get(key)
    if field is None:
        field = GF2m(m, poly, prim)
        _FIELD_CACHE[key] = field
        _FIELD_CACHE[(m, poly, field.primitive_element)] = field
    return field


# ======================================================================================
# Numba kernels
# ======================================================================================
#
# Everything is table driven:
#   mul[a, b]        full 256 x 256 product table of the field
#   gt[f, j]         f * g_(j+1), g = generator polynomial, highest degree first (g_0 = 1)
#   t64[b, f, w]     the same products packed into 64-bit words for the register LFSR
#                    (b < 8: slicing-by-8 tables, b = 8: single step)
#   flat, off        shifted geometric sequences (see _geometric_tables): rows 0 .. nr - 1 of
#                    off turn a remainder into syndromes, row nr + j - 1 evaluates the term
#                    coeff * x^j of a polynomial at every position of the codeword (Chien
#                    search, Forney's formula)
#   tab8[_INV]       inverses              tab8[_APOW][p]   alpha^p
#   tab8[_FCR][p]    alpha^(p (1 - c)), the X^(1-c) factor of Forney's formula
#   tab16[_QS]       solutions of y^2 + y = c         tab16[_ALOG]   log base alpha, or -1
#
# Codeword arrays are stored highest degree first (column 0 is the x^(ns-1) coefficient), as
# in galois. "Position" p below means degree, so p = ns - 1 - column.

_JIT = dict(cache=True, nogil=True)
_INV, _APOW, _FCR = 0, 1, 2
_BLOCK = 16  # words per pass of the decoder (a multiple of 4)
_QS, _ALOG = 0, 1

# Per-codeword outcomes, kept in a status array for testing and diagnostics.
ST_CLEAN = 0  # zero syndrome, nothing to do
ST_CORRECTED = 1  # errors and/or erasures corrected
ST_TOO_MANY_ERASURES = 2  # more than d - 1 erasures
ST_BEYOND_BOUND = 3  # 2 * errors + erasures > d - 1
ST_BAD_LOCATOR = 4  # locator does not have the right number of roots inside the codeword
ST_FORNEY = 5  # zero denominator in Forney's formula (cannot happen for a valid alpha)


@njit(**_JIT)
def _parity_reg(src, srow, ks, nr, nw, t64, dst, drow, dcol):
    """
    Remainder of (src[srow, :ks] as a polynomial) * x^nr modulo g(x), for nr <= 32, written to
    dst[drow, dcol : dcol + nr].

    The LFSR state lives in up to four 64-bit registers (byte j of the state is the coefficient
    of x^(nr-1-j)), and eight symbols are absorbed per step with slicing-by-8 tables.
    """
    M = np.uint64(0xFF)
    s0 = np.uint64(0)
    s1 = np.uint64(0)
    s2 = np.uint64(0)
    s3 = np.uint64(0)
    nb8 = ks >> 3
    for blk in range(nb8):
        i = blk << 3
        v0 = (s0 & M) ^ np.uint64(src[srow, i])
        v1 = ((s0 >> np.uint64(8)) & M) ^ np.uint64(src[srow, i + 1])
        v2 = ((s0 >> np.uint64(16)) & M) ^ np.uint64(src[srow, i + 2])
        v3 = ((s0 >> np.uint64(24)) & M) ^ np.uint64(src[srow, i + 3])
        v4 = ((s0 >> np.uint64(32)) & M) ^ np.uint64(src[srow, i + 4])
        v5 = ((s0 >> np.uint64(40)) & M) ^ np.uint64(src[srow, i + 5])
        v6 = ((s0 >> np.uint64(48)) & M) ^ np.uint64(src[srow, i + 6])
        v7 = (s0 >> np.uint64(56)) ^ np.uint64(src[srow, i + 7])
        s0 = (s1 ^ t64[0, v0, 0] ^ t64[1, v1, 0] ^ t64[2, v2, 0] ^ t64[3, v3, 0]
              ^ t64[4, v4, 0] ^ t64[5, v5, 0] ^ t64[6, v6, 0] ^ t64[7, v7, 0])  # fmt: skip
        if nw > 1:
            s1 = (s2 ^ t64[0, v0, 1] ^ t64[1, v1, 1] ^ t64[2, v2, 1] ^ t64[3, v3, 1]
                  ^ t64[4, v4, 1] ^ t64[5, v5, 1] ^ t64[6, v6, 1] ^ t64[7, v7, 1])  # fmt: skip
            if nw > 2:
                s2 = (s3 ^ t64[0, v0, 2] ^ t64[1, v1, 2] ^ t64[2, v2, 2] ^ t64[3, v3, 2]
                      ^ t64[4, v4, 2] ^ t64[5, v5, 2] ^ t64[6, v6, 2] ^ t64[7, v7, 2])  # fmt: skip
                if nw > 3:
                    s3 = (t64[0, v0, 3] ^ t64[1, v1, 3] ^ t64[2, v2, 3] ^ t64[3, v3, 3]
                          ^ t64[4, v4, 3] ^ t64[5, v5, 3] ^ t64[6, v6, 3] ^ t64[7, v7, 3])  # fmt: skip
    for i in range(nb8 << 3, ks):
        f = (s0 & M) ^ np.uint64(src[srow, i])
        s0 = ((s0 >> np.uint64(8)) | (s1 << np.uint64(56))) ^ t64[8, f, 0]
        if nw > 1:
            s1 = ((s1 >> np.uint64(8)) | (s2 << np.uint64(56))) ^ t64[8, f, 1]
            if nw > 2:
                s2 = ((s2 >> np.uint64(8)) | (s3 << np.uint64(56))) ^ t64[8, f, 2]
                if nw > 3:
                    s3 = (s3 >> np.uint64(8)) ^ t64[8, f, 3]
    for j in range(nr):
        sh = np.uint64((j & 7) << 3)
        wd = j >> 3
        if wd == 0:
            dst[drow, dcol + j] = (s0 >> sh) & M
        elif wd == 1:
            dst[drow, dcol + j] = (s1 >> sh) & M
        elif wd == 2:
            dst[drow, dcol + j] = (s2 >> sh) & M
        else:
            dst[drow, dcol + j] = (s3 >> sh) & M


@njit(**_JIT)
def _parity_slide1(src, srow, ks, nr, gt, w, dst, drow, dcol):
    """Same remainder for any nr, by in-place synthetic division in the work buffer w."""
    for i in range(ks):
        w[i] = src[srow, i]
    for i in range(ks, ks + nr):
        w[i] = 0
    for i in range(ks):
        f = w[i]
        for j in range(nr):
            w[i + 1 + j] ^= gt[f, j]
    for j in range(nr):
        dst[drow, dcol + j] = w[ks + j]


@njit(**_JIT)
def _parity_slide4(src, srow, ks, nr, gt, w0, w1, w2, w3, dst, drow, dcol):
    """
    _parity_slide1 for the four rows srow .. srow + 3 at once. Interleaving the rows lets the
    CPU overlap the four otherwise serial load -> xor -> store chains.
    """
    for i in range(ks):
        w0[i] = src[srow, i]
        w1[i] = src[srow + 1, i]
        w2[i] = src[srow + 2, i]
        w3[i] = src[srow + 3, i]
    for i in range(ks, ks + nr):
        w0[i] = 0
        w1[i] = 0
        w2[i] = 0
        w3[i] = 0
    for i in range(ks):
        f0 = w0[i]
        f1 = w1[i]
        f2 = w2[i]
        f3 = w3[i]
        for j in range(nr):
            w0[i + 1 + j] ^= gt[f0, j]
        for j in range(nr):
            w1[i + 1 + j] ^= gt[f1, j]
        for j in range(nr):
            w2[i + 1 + j] ^= gt[f2, j]
        for j in range(nr):
            w3[i + 1 + j] ^= gt[f3, j]
    for j in range(nr):
        dst[drow, dcol + j] = w0[ks + j]
        dst[drow + 1, dcol + j] = w1[ks + j]
        dst[drow + 2, dcol + j] = w2[ks + j]
        dst[drow + 3, dcol + j] = w3[ks + j]


@njit(**_JIT)
def _parity_rows(src, srow, nrows, ks, nr, nw, t64, gt, w0, w1, w2, w3, dst, drow, dcol):
    """Remainders for rows srow .. srow + nrows - 1 (nrows <= 4) into dst[drow + b, dcol:]."""
    if nr == 0:
        return
    if nw > 0:
        for b in range(nrows):
            _parity_reg(src, srow + b, ks, nr, nw, t64, dst, drow + b, dcol)
    elif nrows == 4:
        _parity_slide4(src, srow, ks, nr, gt, w0, w1, w2, w3, dst, drow, dcol)
    else:
        for b in range(nrows):
            _parity_slide1(src, srow + b, ks, nr, gt, w0, dst, drow + b, dcol)


# -------------------------------------------------------------------------------- encode
@njit(**_JIT)
def _encode_range(msg, out, lo, hi, nr, nw, parity_only, t64, gt):
    ks = msg.shape[1]
    dcol = 0 if parity_only else ks
    wl = ks + nr if nw == 0 else 1
    w0 = np.empty(wl, np.uint8)
    w1 = np.empty(wl, np.uint8)
    w2 = np.empty(wl, np.uint8)
    w3 = np.empty(wl, np.uint8)
    r = lo
    while r < hi:
        nb = min(4, hi - r)
        if not parity_only:
            for b in range(nb):
                for i in range(ks):
                    out[r + b, i] = msg[r + b, i]
        _parity_rows(msg, r, nb, ks, nr, nw, t64, gt, w0, w1, w2, w3, out, r, dcol)
        r += nb


@njit(**_JIT)
def _conv_range(msg, out, lo, hi, nr, gt):
    """Non-systematic encoding: out = msg(x) * g(x)."""
    ks = msg.shape[1]
    for r in range(lo, hi):
        for i in range(ks + nr):
            out[r, i] = 0
        for i in range(ks):
            f = msg[r, i]
            out[r, i] ^= f
            for j in range(nr):
                out[r, i + 1 + j] ^= gt[f, j]


@njit(**_JIT)
def _quotient_range(cw, out, lo, hi, nr, gt):
    """Non-systematic message recovery: out = floor(cw(x) / g(x))."""
    ns = cw.shape[1]
    ks = ns - nr
    w = np.empty(ns, np.uint8)
    for r in range(lo, hi):
        for i in range(ns):
            w[i] = cw[r, i]
        for i in range(ks):
            f = w[i]
            out[r, i] = f
            for j in range(nr):
                w[i + 1 + j] ^= gt[f, j]


# -------------------------------------------------------------------------------- detect
@njit(**_JIT)
def _detect_range(cw, det, lo, hi, nr, nw, t64, gt):
    ns = cw.shape[1]
    ks = ns - nr
    rem = np.zeros((4, nr + 1), np.uint8)
    wl = ks + nr if nw == 0 else 1
    w0 = np.empty(wl, np.uint8)
    w1 = np.empty(wl, np.uint8)
    w2 = np.empty(wl, np.uint8)
    w3 = np.empty(wl, np.uint8)
    r = lo
    while r < hi:
        nb = min(4, hi - r)
        _parity_rows(cw, r, nb, ks, nr, nw, t64, gt, w0, w1, w2, w3, rem, 0, 0)
        for b in range(nb):
            nz = np.uint8(0)
            for j in range(nr):
                nz |= rem[b, j] ^ cw[r + b, ks + j]
            det[r + b] = nz != 0
        r += nb


# -------------------------------------------------------------------------------- decode
@njit(**_JIT)
def _add_rows(acc, length, flat, off, row, sym, first, count, step):
    """
    acc[t] ^= sum over k < count of flat[off[row + k * step, sym[first + k * step]] + t], t < length.

    Four table rows are folded in per pass (offset 0 is a block of zeros and fills up the last
    pass). Callers round length up to a multiple of 64 so that the loop is all SIMD with no scalar
    tail; whatever lands beyond the real length is junk that nobody reads. The rows are taken as
    slices because indexing flat[offset + t] directly would make Numba emit negative-index
    wraparound code, which stops LLVM from vectorising the loop.
    """
    k = 0
    while k < count:
        i0 = k * step
        o0 = np.int64(off[row + i0, sym[first + i0]])
        o1 = np.int64(0)
        o2 = np.int64(0)
        o3 = np.int64(0)
        if k + 1 < count:
            o1 = np.int64(off[row + i0 + step, sym[first + i0 + step]])
        if k + 2 < count:
            o2 = np.int64(off[row + i0 + 2 * step, sym[first + i0 + 2 * step]])
        if k + 3 < count:
            o3 = np.int64(off[row + i0 + 3 * step, sym[first + i0 + 3 * step]])
        r0 = flat[o0 : o0 + length]
        r1 = flat[o1 : o1 + length]
        r2 = flat[o2 : o2 + length]
        r3 = flat[o3 : o3 + length]
        for t in range(length):
            acc[t] ^= r0[t] ^ r1[t] ^ r2[t] ^ r3[t]
        k += 4


@njit(inline="always", **_JIT)
def _correct(
    cw, er, use_er, out, r, u, rm, nr, closed_form, mul, tab8, tab16, flat, off,
    syn, spz, gam, lam, bmw, dz, lt, om, pos, ev, acc, acc2,
):  # fmt: skip
    """
    Corrects row r of cw, whose remainder modulo g(x) (erased symbols taken as zero) is rm and
    is known to be non-zero. Writes the corrected symbols into out[r] and returns
    (status, number of errors).

    This is the algorithm of galois' decoder step for step: syndromes, erasure locator, modified
    syndromes, the same Berlekamp-Massey recursion, a locator root search and Forney's formula.
    The same words are therefore accepted, rejected and mis-corrected.

    Two things below are for speed only. Work arrays are never sliced or re-bound, because either
    costs an atomic reference-count update per use. And an index that LLVM cannot prove to be
    non-negative is written np.uint64(...): that drops the negative-index wraparound test Numba
    would otherwise put into the loop.
    """
    ns = cw.shape[1]
    oc = out.shape[1]
    len_p = (ns + 63) & ~63
    pad = nr + 2  # spz[pad + l] holds S'_l; spz[:pad] is never written and stays zero

    # 1. Syndromes S_l = r(alpha^(c + l)) = sum_i rm[i] * alpha^(c e_i) * (alpha^e_i)^l with
    #    e_i = nr - 1 - i: a sum of scaled geometric sequences in l.
    len_s = (nr + 63) & ~63
    for l in range(len_s):
        syn[l] = 0
    _add_rows(syn, len_s, flat, off, 0, rm, 0, nr, 1)

    # 2. Erasure locator Gamma(x) = prod (1 - alpha^p x), and
    # 3. modified syndromes S'(x) = Gamma(x) S(x) mod x^(d-1).
    if u == 0:
        for l in range(nr):
            spz[np.uint64(pad + l)] = syn[l]
    else:
        cnt = 0
        for col in range(ns):  # branch-free: only erased columns advance the cursor
            pos[cnt] = ns - 1 - col
            cnt += er[r, col]
        gam[0] = 1
        for i in range(1, u + 1):
            gam[i] = 0
        for k in range(u):
            y = tab8[_APOW, pos[k]]
            for i in range(k + 1, 0, -1):
                gam[i] ^= mul[y, gam[i - 1]]
        for l in range(nr):
            s = np.uint8(0)
            top = l if l < u else u
            for i in range(top + 1):
                s ^= mul[gam[i], syn[np.uint64(l - i)]]
            spz[np.uint64(pad + l)] = s

    # 4. Berlekamp-Massey on S'_u .. S'_(d-2). lam holds the connection polynomial, lowest
    #    degree first, and its length v + 1 is fixed by the linear complexity v (lam[v] may be 0).
    #    bmw[ib] is the previous connection polynomial, bmw[it] a spare row to save lam into.
    n_s = nr - u
    base = pad + u
    v = 0
    lam[0] = 1
    for i in range(1, n_s + 2):
        lam[i] = 0
    ib = 0
    it = 1
    bmw[ib, 0] = 1
    lb = 0  # degree bound of bmw[ib]
    m = 1
    bb = np.uint8(1)
    step = 0
    while step < n_s:
        d = np.uint8(0)
        for i in range(v + 1):
            d ^= mul[spz[np.uint64(base + step - i)], lam[i]]
        if d == 0:
            # A zero discrepancy only advances m, and once the locator is complete every
            # remaining one is zero. So measure the whole run of zeros here, 16 steps at a time,
            # with loops that have no dependency from one step to the next.
            run = 1
            nxt = step + 1
            while nxt < n_s:
                cnt = min(16, n_s - nxt)
                o = base + nxt
                for j in range(cnt):
                    dz[j] = spz[np.uint64(o + j)]
                for i in range(1, v + 1):
                    li = lam[i]
                    for j in range(cnt):
                        dz[j] ^= mul[li, spz[np.uint64(o + j - i)]]
                k = 0
                while k < cnt and dz[k] == 0:
                    k += 1
                run += k
                nxt += k
                if k < cnt:
                    break
            m += run
            step += run
            continue
        coef = mul[d, tab8[_INV, bb]]
        span = lb + 1  # x^m * bmw[ib] reaches lam[m] .. lam[m + lb], never beyond lam[n_s]
        if m + lb > n_s:
            span = n_s - m + 1
        if 2 * v > step:
            for i in range(span):
                lam[np.uint64(m + i)] ^= mul[coef, bmw[ib, i]]
            m += 1
        else:
            for i in range(v + 1):
                bmw[it, i] = lam[i]
            for i in range(span):
                lam[np.uint64(m + i)] ^= mul[coef, bmw[ib, i]]
            lb = v
            v = step + 1 - v
            swap = ib
            ib = it
            it = swap
            bb = d
            m = 1
        step += 1

    if 2 * v + u > nr:
        return ST_BEYOND_BOUND, 0

    # 5. Error positions. galois runs a Chien search on Gamma(x) * Lambda(x) over the whole design
    #    length and accepts only if it finds u + v distinct roots, all inside the received word.
    #    Gamma's roots are the erasures, so that is the same as: Lambda has v distinct roots
    #    alpha^-p with p < ns, none of them at an erased position.
    if v > 0:
        if lam[v] == 0:
            return ST_BAD_LOCATOR, 0
        if closed_form and v == 1:
            p = np.int64(tab16[_ALOG, lam[1]])
            if p < 0 or p >= ns:
                return ST_BAD_LOCATOR, 0
            if use_er and er[r, ns - 1 - p]:
                return ST_BAD_LOCATOR, 0
            pos[u] = p
        elif closed_form and v == 2:
            # 1 + a x + b x^2 = 0 with x = (a / b) y  <=>  y^2 + y = b / a^2
            a = lam[1]
            if a == 0:
                return ST_BAD_LOCATOR, 0
            ia = tab8[_INV, a]
            y0 = np.int64(tab16[_QS, mul[lam[2], mul[ia, ia]]])
            if y0 < 0:
                return ST_BAD_LOCATOR, 0
            sc = mul[a, tab8[_INV, lam[2]]]
            p0 = np.int64(tab16[_ALOG, tab8[_INV, mul[sc, y0]]])
            p1 = np.int64(tab16[_ALOG, tab8[_INV, mul[sc, y0 ^ 1]]])
            if p0 < 0 or p0 >= ns or p1 < 0 or p1 >= ns:
                return ST_BAD_LOCATOR, 0
            if use_er and (er[r, ns - 1 - p0] or er[r, ns - 1 - p1]):
                return ST_BAD_LOCATOR, 0
            pos[u] = p0
            pos[u + 1] = p1
        else:
            # Chien search, all positions at once: acc[p] = Lambda(alpha^-p) = 1 + sum_j lam[j] *
            # (alpha^-j)^p is again a sum of scaled geometric sequences, this time in p.
            for p in range(len_p):
                acc[p] = 1
            _add_rows(acc, len_p, flat, off, nr, lam, 1, v, 1)
            found = 0
            for p in range(ns):  # branch-free: every p is written, only roots advance the cursor
                pos[np.uint64(u + found)] = p
                found += acc[p] == 0
            if found != v:
                return ST_BAD_LOCATOR, 0
            if use_er:
                for t in range(v):
                    if er[r, ns - 1 - pos[u + t]]:
                        return ST_BAD_LOCATOR, 0

    # 6. Forney: E = Omega'(X^-1) / Lambda_total'(X^-1) * X^(1 - c), where
    #    Lambda_total = Gamma * Lambda and Omega' = Lambda * S' mod x^(d-1). Berlekamp-Massey
    #    guarantees the coefficients of Omega' from x^(u+v) upwards are zero.
    tot = u + v
    if u == 0:
        for i in range(tot + 1):
            lt[i] = lam[i]
    else:
        for i in range(tot + 1):
            lt[i] = 0
        for i in range(u + 1):
            gi = gam[i]
            for j in range(v + 1):
                lt[i + j] ^= mul[gi, lam[j]]
    # om[l] = sum_i lam[i] * S'_(l - i). The zeros in front of the syndromes let every lam[i] run
    # over the full length: no short loops of varying length.
    for l in range(tot):
        om[l] = 0
    for i in range(v + 1):
        li = lam[i]
        o = pad - i
        for l in range(tot):
            om[l] ^= mul[li, spz[np.uint64(o + l)]]
    if tot == 1:
        if lt[1] == 0:
            return ST_FORNEY, 0
        ev[0] = mul[mul[om[0], tab8[_INV, lt[1]]], tab8[_FCR, pos[0]]]
    else:
        # Evaluate both polynomials at every position of the word at once, with the Chien tables:
        #   Omega'(alpha^-p)        = om[0] + sum_(l >= 1) om[l] * (alpha^-l)^p
        #   Lambda_total'(alpha^-p) = lt[1] + sum_(k >= 1) lt[2k + 1] * (alpha^-2k)^p
        # (in characteristic 2 the derivative keeps the odd-degree terms only).
        cn = om[0]
        cd = lt[1]
        for p in range(len_p):
            acc[p] = cn
            acc2[p] = cd
        _add_rows(acc, len_p, flat, off, nr, om, 1, tot - 1, 1)
        _add_rows(acc2, len_p, flat, off, nr + 1, lt, 3, (tot - 1) // 2, 2)
        for t in range(tot):
            p = pos[t]
            den = acc2[p]
            if den == 0:
                return ST_FORNEY, 0
            ev[t] = mul[mul[acc[p], tab8[_INV, den]], tab8[_FCR, p]]

    # 7. Apply. Erased symbols were taken as zero, so they are replaced; errors are added.
    for t in range(tot):
        col = ns - 1 - pos[t]
        if col < oc:
            if t < u:
                out[r, col] = ev[t]
            else:
                out[r, col] ^= ev[t]
    return ST_CORRECTED, v


@njit(**_JIT)
def _decode_range(
    cw, er, use_er, out, nerr, stat, lo, hi, nr, nw, closed_form, mul, tab8, tab16, t64, gt, flat, off
):  # fmt: skip
    """
    Decodes rows lo .. hi - 1 of cw. out receives the first out.shape[1] symbols of every decoded
    word (the whole word, or just the message of a systematic code), nerr the number of corrected
    errors or -1, stat one of the ST_* codes.
    """
    ns = cw.shape[1]
    ks = ns - nr
    oc = out.shape[1]
    rem = np.zeros((_BLOCK, nr + 1), np.uint8)
    zr = np.zeros((_BLOCK, ns), np.uint8) if use_er else np.zeros((1, 1), np.uint8)
    ucnt = np.zeros(_BLOCK, np.int64)
    wl = ks + nr if nw == 0 else 1
    w0 = np.empty(wl, np.uint8)
    w1 = np.empty(wl, np.uint8)
    w2 = np.empty(wl, np.uint8)
    w3 = np.empty(wl, np.uint8)
    rm = np.zeros(nr + 1, np.uint8)
    syn = np.zeros(((nr + 63) & ~63) + 8, np.uint8)
    spz = np.zeros(2 * nr + 4, np.uint8)
    gam = np.zeros(nr + 2, np.uint8)
    lam = np.zeros(nr + 2, np.uint8)
    bmw = np.zeros((2, nr + 2), np.uint8)
    dz = np.zeros(16, np.uint8)
    lt = np.zeros(nr + 2, np.uint8)
    om = np.zeros(nr + 2, np.uint8)
    ev = np.zeros(nr + 2, np.uint8)
    pos = np.zeros(nr + ns + 2, np.int64)
    acc = np.zeros((ns + 63) & ~63, np.uint8)
    acc2 = np.zeros((ns + 63) & ~63, np.uint8)

    r0 = lo
    while r0 < hi:
        nb = min(_BLOCK, hi - r0)
        for b in range(nb):
            for i in range(oc):
                out[r0 + b, i] = cw[r0 + b, i]
            ucnt[b] = 0
        # Remainder of every word modulo g(x): zero if and only if all syndromes are zero. A
        # block of words goes through this stage, then through correction, which keeps the
        # tables of each stage in the CPU cache.
        if use_er:
            for b in range(nb):
                u = 0
                for i in range(ns):
                    e = er[r0 + b, i]
                    u += e
                    zr[b, i] = 0 if e else cw[r0 + b, i]
                ucnt[b] = u
            for b in range(0, nb, 4):
                _parity_rows(zr, b, min(4, nb - b), ks, nr, nw, t64, gt, w0, w1, w2, w3, rem, b, 0)
            for b in range(nb):
                for j in range(nr):
                    rem[b, j] ^= zr[b, ks + j]
        else:
            for b in range(0, nb, 4):
                _parity_rows(cw, r0 + b, min(4, nb - b), ks, nr, nw, t64, gt, w0, w1, w2, w3, rem, b, 0)
            for b in range(nb):
                for j in range(nr):
                    rem[b, j] ^= cw[r0 + b, ks + j]

        for b in range(nb):
            r = r0 + b
            u = ucnt[b]
            if u > nr:
                nerr[r] = -1
                stat[r] = ST_TOO_MANY_ERASURES
                continue
            nz = np.uint8(0)
            for j in range(nr):
                rm[j] = rem[b, j]
                nz |= rem[b, j]
            if nz == 0:
                # Already a codeword once the erased symbols are zeroed.
                nerr[r] = 0
                if u == 0:
                    stat[r] = ST_CLEAN
                else:
                    for i in range(oc):
                        if er[r, i]:
                            out[r, i] = 0
                    stat[r] = ST_CORRECTED
                continue
            code, v = _correct(
                cw, er, use_er, out, r, u, rm, nr, closed_form, mul, tab8, tab16, flat, off,
                syn, spz, gam, lam, bmw, dz, lt, om, pos, ev, acc, acc2,
            )  # fmt: skip
            stat[r] = code
            nerr[r] = v if code == ST_CORRECTED else -1
        r0 += nb


# ======================================================================================
# The codec
# ======================================================================================

# The kernels release the GIL, so big batches are split over plain Python threads. That needs no
# second, parallel compilation of every kernel, and unlike Numba's default threading layer it
# is safe to use from several threads at once.

# In the default mode, batches smaller than this many symbols stay on the calling thread.
_PARALLEL_MIN_SYMBOLS = 1 << 18
_NO_ERASURES = np.zeros((1, 1), dtype=np.bool_)
_NO_ERASURES.flags.writeable = False

_num_threads = None  # None: one per available CPU
_pool = None  # (pid, size, executor)
_pool_lock = threading.Lock()


def get_num_threads() -> int:
    """The number of threads large batches are spread over."""
    if _num_threads is not None:
        return _num_threads
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # not available on macOS and Windows
        return os.cpu_count() or 1


def set_num_threads(n) -> None:
    """Sets the number of threads for large batches. 1 turns threading off; ``None`` restores the default."""
    global _num_threads
    if n is not None:
        n = operator.index(n)
        if n < 1:
            raise ValueError(f"Argument 'n' must be at least 1, not {n}.")
    _num_threads = n


def _executor(size: int) -> ThreadPoolExecutor:
    """
    A shared pool of at least `size` worker threads. It is replaced when a bigger one is needed
    and after a fork, which leaves the child without the threads. A replaced pool is not shut
    down, since another thread may be about to submit to it; its idle threads end when it is
    garbage collected.
    """
    global _pool
    with _pool_lock:
        pid = os.getpid()
        if _pool is None or _pool[0] != pid or _pool[1] < size:
            _pool = (pid, size, ThreadPoolExecutor(max_workers=size, thread_name_prefix="fastrs"))
        return _pool[2]


def _geometric_tables(gf: GF2m, ratios, scales, length: int, base: int):
    """
    Lookup tables for sums of scaled geometric sequences.

    ``ratios[k]`` and ``scales[k]`` are the logarithms (base the primitive element g) of a ratio
    rho_k and a factor sigma_k. Returns ``(rows, off)``; once ``rows`` sits at position ``base`` of
    a byte array ``flat`` that starts with a block of zeros,

        flat[off[k, s] + t] == s * sigma_k * rho_k**t        for 0 <= t < length

    holds for every field element s (``off[k, 0]`` is 0, the block of zeros).

    Multiplying the sequence rho^t by a constant only moves it to another coset of the group
    generated by rho and rotates it. So one stored period per coset, with an offset per (k, s),
    replaces a 256-entry product table per (k, t), and a whole sequence is fetched as one
    contiguous slice.
    """
    order = gf.order - 1
    exp, log = gf._exp, gf._log
    elements = np.arange(1, gf.order)
    off = np.zeros((len(ratios), 256), dtype=np.int32)
    blocks = [np.zeros(0, dtype=np.uint8)]
    size = base
    for k, (x, scale) in enumerate(zip(ratios, scales)):
        x %= order
        cosets = math.gcd(x, order)  # gcd(0, order) == order
        period = order // cosets
        step_inv = pow(x // cosets, -1, period) if period > 1 else 0
        row_len = period + length - 1
        # Row r is g^r * rho^t; g^(r + cosets * a) * rho^t is the same row started at a * step_inv.
        rows = exp[(np.arange(cosets)[:, None] + x * np.arange(row_len)[None, :]) % order]
        e = (log[elements] + scale) % order
        off[k, 1 : gf.order] = size + (e % cosets) * row_len + ((e // cosets) * step_inv) % period
        blocks.append(rows.astype(np.uint8).ravel())
        size += cosets * row_len
    return np.concatenate(blocks), off


def _galois_module(field):
    """The galois module if `field` is one of its FieldArray classes, else None."""
    galois = sys.modules.get("galois")
    if galois is not None and isinstance(field, type) and issubclass(field, galois.FieldArray):
        return galois
    return None


def _ro(array: np.ndarray) -> np.ndarray:
    """
    A read-only view. Kernel inputs always go through this, so Numba compiles (and caches) each
    kernel once, whether or not the caller's array happens to be writable.
    """
    view = array.view()
    view.flags.writeable = False
    return view


def _to_int(value, name: str) -> int:
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"Argument {name!r} must be an integer, not {type(value)}.") from None


class ReedSolomon:
    """
    A general RS(n, k) code over GF(2^m), 2 <= m <= 8, with the interface of ``galois.ReedSolomon``.

    Arguments:
        n: The codeword size. ``n`` must divide ``2^m - 1``; ``n = 2^m - 1`` is a primitive code.
        k: The message size. Give ``k``, ``d`` or both (then ``d = n - k + 1`` must hold).
        d: The design distance.
        field: The alphabet. ``None`` picks GF(2^m) with ``2^(m-1) <= n < 2^m`` and MATLAB's default
            primitive polynomial, as galois does. Otherwise a :func:`GF` field or a ``galois.GF(2**m)``
            class; with a galois class the results are arrays of that class.
        alpha: A primitive ``n``-th root of unity. Default: ``primitive_element ** ((2^m - 1) / n)``.
        c: The first consecutive power of ``alpha`` among the generator roots
            ``alpha^c, ..., alpha^(c+d-2)``. ``c = 1`` (the default) is a narrow-sense code.
        systematic: Whether codewords are the message followed by parity (default) or ``m(x) g(x)``.
        parallel: ``None`` (default) spreads large batches over :func:`get_num_threads` threads,
            ``True`` does so for every batch of at least 8 words, ``False`` never does. Also
            settable later as ``rs.parallel``.
    """

    def __init__(self, n, k=None, d=None, field=None, alpha=None, c=1, systematic=True, *, parallel=None):
        n = _to_int(n, "n")
        k = None if k is None else _to_int(k, "k")
        d = None if d is None else _to_int(d, "d")
        c = _to_int(c, "c")
        if not isinstance(systematic, (bool, np.bool_)):
            raise TypeError(f"Argument 'systematic' must be a bool, not {type(systematic)}.")
        if d is not None and not d >= 1:
            raise ValueError(f"Argument 'd' must be at least 1, not {d}.")
        if not c >= 0:
            raise ValueError(f"Argument 'c' must be at least 0, not {c}.")

        self._galois = None
        if field is None:
            m = n.bit_length()
            if m not in _MATLAB_POLY:
                raise ValueError(
                    f"The default field for n = {n} would be GF(2^{m}); only GF(2^m) with 2 <= m <= 8 is supported."
                )
            gf = GF(1 << m, _MATLAB_POLY[m])
            self._field = gf
        elif isinstance(field, GF2m):
            gf = self._field = field
        else:
            try:
                spec = (int(field.order), int(field.irreducible_poly), int(field.primitive_element))
            except (AttributeError, TypeError, ValueError):
                raise TypeError(
                    "Argument 'field' must be None, a fastrs.GF(...) field or a galois.GF(2**m) class, "
                    f"not {field!r}."
                ) from None
            gf = GF(*spec)
            self._field = field
            self._galois = _galois_module(field)
        self._gf = gf
        q = gf.order

        if not 1 <= n < q:
            raise ValueError(f"Argument 'n' must be in [1, {q}), not {n}.")
        if alpha is None:
            if (q - 1) % n != 0:
                raise ValueError(f"There are no primitive {n}-th roots of unity in {gf.name}.")
            log_alpha = (q - 1) // n
        else:
            alpha = int(alpha)
            if not 0 < alpha < q:
                raise ValueError(f"Argument 'alpha' must be a non-zero element of {gf.name}, not {alpha}.")
            log_alpha = int(gf._log[alpha])
            if (q - 1) // math.gcd(log_alpha, q - 1) != n:
                raise ValueError(f"Argument 'alpha' = {alpha} is not a primitive {n}-th root of unity in {gf.name}.")

        if d is not None and k is not None:
            if not d == n - k + 1:
                raise ValueError(
                    "Arguments 'k' and 'd' were provided but are inconsistent. For Reed-Solomon codes, d = n - k + 1."
                )
        elif d is not None:
            k = n - (d - 1)
        elif k is not None:
            d = (n - k) + 1
        else:
            raise ValueError("Argument 'k' or 'd' must be provided to define the code size.")
        if not 1 <= k <= n:
            raise ValueError(f"Argument 'k' must be in [1, n] = [1, {n}], not {k}.")

        self._n, self._k, self._d, self._c = n, k, d, c
        self._systematic = bool(systematic)
        self.parallel = parallel
        self._closed_form = True  # closed-form root finding for 1 and 2 errors (see _correct)
        self._G = self._H = self._h_poly = None
        nr = self._nr = n - k

        mul, exp = gf._mul, gf._exp
        idx = np.arange(n)
        apow = exp[(log_alpha * idx) % (q - 1)].astype(np.uint8)  # alpha^i
        self._alpha = int(apow[1 % n])
        self._roots = np.ascontiguousarray(apow[(c % n + np.arange(nr)) % n])

        gen = np.array([1], dtype=np.uint8)  # g(x) = prod (x - root), highest degree first
        for root in self._roots:
            nxt = np.zeros(gen.size + 1, dtype=np.uint8)
            nxt[:-1] = gen
            nxt[1:] ^= mul[root][gen]
            gen = nxt
        self._gen = gen
        self._gt = np.ascontiguousarray(mul[:, gen[1:]])

        if 1 <= nr <= 32:
            # Slicing-by-8 tables: sl[b, v] is what a symbol v at offset b of an 8-symbol block
            # contributes to the LFSR state once the whole block has been shifted in. sl[8] is the
            # single-symbol step. The state is padded with zeros to a whole number of words.
            self._nw = nw = (nr + 7) // 8
            sl = np.zeros((9, 256, nw * 8), dtype=np.uint8)
            sl[8, :, :nr] = self._gt
            for b in range(8):
                buf = np.zeros((256, 8 + nr), dtype=np.uint8)
                buf[:, b] = np.arange(256)
                for i in range(b, 8):
                    buf[:, i + 1 : i + 1 + nr] ^= self._gt[buf[:, i]]
                sl[b, :, :nr] = buf[:, 8:]
            self._t64 = sl.view("<u8").astype(np.uint64)
        else:
            self._nw = 0  # byte-wise synthetic division instead
            self._t64 = np.zeros((1, 1, 1), dtype=np.uint64)

        tab8 = np.zeros((3, 256), dtype=np.uint8)
        tab8[_INV] = gf._inv
        tab8[_APOW, :n] = apow
        tab8[_FCR, :n] = apow[(idx * ((1 - c) % n)) % n]
        tab16 = np.full((2, 256), -1, dtype=np.int16)
        tab16[_QS] = gf._qs
        tab16[_ALOG, apow] = idx
        self._tab8, self._tab16 = tab8, tab16

        # Syndromes from the remainder: S_l = sum_i rem[i] * alpha^(c e) * (alpha^e)^l, e = nr - 1 - i.
        # The tables start with a block of zeros (the "row" of the element 0) and end with slack,
        # because the kernels read rows in whole 64-byte steps.
        zeros = np.zeros(((n + 63) & ~63) + 64, dtype=np.uint8)
        e = nr - 1 - np.arange(nr)
        s_rows, s_off = _geometric_tables(
            gf, (e * log_alpha).tolist(), (e * (c % n) * log_alpha).tolist(), nr, zeros.size
        )
        # Polynomial evaluation at every position p: sum_j coeff[j] * (alpha^-j)^p. Used for the Chien
        # search (j <= (d - 1) / 2) and for Forney's formula (j <= d - 2).
        j = np.arange(1, nr)
        c_rows, c_off = _geometric_tables(gf, (-j * log_alpha).tolist(), [0] * j.size, n, zeros.size + s_rows.size)
        self._flat = np.concatenate((zeros, s_rows, c_rows, zeros))
        self._off = np.concatenate((s_off, c_off))

    # ------------------------------------------------------------------ representation
    def __repr__(self) -> str:
        return f"<Reed-Solomon Code: [{self.n}, {self.k}, {self.d}] over {self._gf.name}>"

    def __str__(self) -> str:
        return (
            "Reed-Solomon Code:"
            f"\n  [n, k, d]: [{self.n}, {self.k}, {self.d}]"
            f"\n  field: {self._gf.name}"
            f"\n  generator_poly: {_poly_str(self._gen)}"
            f"\n  is_primitive: {self.is_primitive}"
            f"\n  is_narrow_sense: {self.is_narrow_sense}"
            f"\n  is_systematic: {self.is_systematic}"
        )

    def __reduce__(self):
        args = (self._n, self._k, self._field, self._alpha, self._c, self._systematic, self.parallel)
        return _rebuild, args

    # ------------------------------------------------------------------ helpers
    def _wrap(self, array: np.ndarray) -> np.ndarray:
        """Returns the array as the user's galois field class, if one was given."""
        if self._galois is None:
            return array
        view = getattr(self._field, "_view", None)  # skips galois' O(size) range check
        return view(array) if view is not None else array.view(self._field)

    def _symbols(self, array, name: str, lo: int, hi: int):
        """Validates a 1-D or 2-D symbol array; returns it as C-contiguous (N, len) uint8."""
        a = np.asarray(array)
        if a.dtype.kind not in "iu":
            raise TypeError(f"{self._gf.name} arrays must have integer dtypes, not {a.dtype}.")
        if a.ndim not in (1, 2):
            raise ValueError(f"Argument {name!r} can be either 1-D or 2-D, not {a.ndim}-D.")
        if not lo <= a.shape[-1] <= hi:
            raise ValueError(
                f"Argument {name!r} must be a 1-D or 2-D array with last dimension between {lo} and {hi}, "
                f"not shape {a.shape}."
            )
        q = self._gf.order
        if a.size and (a.dtype != np.uint8 or q < 256):
            if int(a.max()) >= q or (a.dtype.kind == "i" and int(a.min()) < 0):
                raise ValueError(f"{self._gf.name} arrays must have elements in `0 <= x < {q}`.")
        is_1d = a.ndim == 1
        a = _ro(np.ascontiguousarray(a, dtype=np.uint8))
        return (a.reshape(1, -1) if is_1d else a), is_1d

    def _run(self, kernel, n_rows: int, n_cols: int, head, tail) -> None:
        """Calls kernel(*head, lo, hi, *tail) over all rows, on several threads if it pays."""
        threads = 1
        if self.parallel is not False and n_rows >= 8:
            if self.parallel or n_rows * n_cols >= _PARALLEL_MIN_SYMBOLS:
                threads = get_num_threads()
        if threads < 2:
            kernel(*head, 0, n_rows, *tail)
            return
        # More pieces than threads, handed out on demand, so that rows which need a lot of
        # correcting do not leave the other threads idle. Pieces are multiples of 4 rows.
        size = (max(64, -(-n_rows // (threads * 4))) + 3) & ~3
        todo = collections.deque((lo, min(lo + size, n_rows)) for lo in range(0, n_rows, size))

        def work():
            while True:
                try:
                    lo, hi = todo.popleft()
                except IndexError:
                    return
                kernel(*head, lo, hi, *tail)

        helpers = min(threads, len(todo)) - 1
        futures = [_executor(threads - 1).submit(work) for _ in range(helpers)]
        work()
        for future in futures:
            future.result()

    # ------------------------------------------------------------------ encode / detect / decode
    def encode(self, message, output="codeword"):
        """
        Encodes the message(s) into codeword(s).

        Arguments:
            message: A ``k``-length vector or ``(N, k)`` matrix. For the shortened ``[n-s, k-s]``
                code pass ``k - s`` symbols; ``n - s`` symbols come back.
            output: ``"codeword"`` (default) or ``"parity"`` for the parity symbols only
                (systematic codes only).
        """
        if output not in ("codeword", "parity"):
            raise ValueError(f"Argument 'output' must be one of ['codeword', 'parity'], not {output!r}.")
        if output == "parity" and not self._systematic:
            raise ValueError("Argument 'output' may only be 'parity' for systematic codes.")
        msg, is_1d = self._symbols(message, "message", 1, self._k)
        n_rows, ks = msg.shape
        nr = self._nr
        if self._systematic:
            parity_only = output == "parity"
            out = np.empty((n_rows, nr if parity_only else ks + nr), dtype=np.uint8)
            tail = (nr, self._nw, parity_only, self._t64, self._gt)
            self._run(_encode_range, n_rows, ks + nr, (msg, out), tail)
        else:
            out = np.empty((n_rows, ks + nr), dtype=np.uint8)
            self._run(_conv_range, n_rows, ks + nr, (msg, out), (nr, self._gt))
        return self._wrap(out[0] if is_1d else out)

    def detect(self, codeword):
        """
        Detects whether errors are present: ``True`` where the word is not a codeword.

        Arguments:
            codeword: An ``n``-length vector or ``(N, n)`` matrix (``n - s`` symbols if shortened).

        Returns:
            A ``bool``, or a boolean array of length ``N``.
        """
        cw, is_1d = self._symbols(codeword, "codeword", self._nr + 1, self._n)
        n_rows, ns = cw.shape
        det = np.empty(n_rows, dtype=np.bool_)
        self._run(_detect_range, n_rows, ns, (cw, det), (self._nr, self._nw, self._t64, self._gt))
        return bool(det[0]) if is_1d else det

    def decode(self, codeword, erasures=None, output="message", errors=False):
        """
        Decodes the codeword(s) into message(s), correcting up to ``t`` symbol errors, or any mix
        of ``v`` errors and ``u`` erasures with ``2 v + u <= d - 1``.

        Arguments:
            codeword: An ``n``-length vector or ``(N, n)`` matrix (``n - s`` symbols if shortened).
            erasures: Optional boolean array of the same shape, ``True`` marking an erased symbol.
            output: ``"message"`` (default) or ``"codeword"`` for the whole corrected codeword.
            errors: If ``True``, also return the number of corrected errors.

        Returns:
            The decoded message(s) or codeword(s). With ``errors=True``, a tuple of that and the
            number of corrected symbol errors per word (an ``int``, or an ``int64`` array of length
            ``N``), not counting erasures. -1 marks a word that could not be corrected; it is
            passed through as received.
        """
        if output not in ("message", "codeword"):
            raise ValueError(f"Argument 'output' must be one of ['message', 'codeword'], not {output!r}.")
        dec, n_errors, _, is_1d = self._decode(codeword, erasures, output)
        if is_1d:
            dec, n_errors = dec[0], int(n_errors[0])
        dec = self._wrap(dec)
        return (dec, n_errors) if errors else dec

    def _decode(self, codeword, erasures, output):
        """decode() with 2-D results, plus the per-word ST_* status codes and the 1-D flag."""
        nr = self._nr
        cw, is_1d = self._symbols(codeword, "codeword", nr + 1, self._n)
        n_rows, ns = cw.shape
        if erasures is None:
            er, use_er = _NO_ERASURES, False
        else:
            er = np.asarray(erasures, dtype=np.bool_)
            shape = (ns,) if is_1d else (n_rows, ns)
            if er.shape != shape:
                raise ValueError(f"Argument 'erasures' must have shape {shape}, not {er.shape}.")
            er, use_er = _ro(np.ascontiguousarray(er)).reshape(n_rows, ns), True

        whole = output == "codeword" or not self._systematic
        out = np.empty((n_rows, ns if whole else ns - nr), dtype=np.uint8)
        n_errors = np.empty(n_rows, dtype=np.int64)
        status = np.empty(n_rows, dtype=np.uint8)
        tail = (
            nr, self._nw, self._closed_form, self._gf._mul, self._tab8, self._tab16,
            self._t64, self._gt, self._flat, self._off,
        )  # fmt: skip
        self._run(_decode_range, n_rows, ns, (cw, er, use_er, out, n_errors, status), tail)

        if output == "message" and not self._systematic:
            msg = np.empty((n_rows, ns - nr), dtype=np.uint8)
            self._run(_quotient_range, n_rows, ns, (_ro(out), msg), (nr, self._gt))
            out = msg
        return out, n_errors, status, is_1d

    # ------------------------------------------------------------------ properties
    @property
    def field(self):
        """The alphabet: the object passed as ``field``, or the default :func:`GF` field."""
        return self._field

    @property
    def n(self) -> int:
        """The codeword size."""
        return self._n

    @property
    def k(self) -> int:
        """The message size."""
        return self._k

    @property
    def d(self) -> int:
        """The minimum distance ``n - k + 1``."""
        return self._d

    @property
    def t(self) -> int:
        """The error-correcting capability ``(d - 1) // 2``."""
        return (self._d - 1) // 2

    @property
    def c(self) -> int:
        """The first consecutive power of ``alpha`` among the generator roots."""
        return self._c

    @property
    def alpha(self):
        """The primitive ``n``-th root of unity whose powers are the generator roots."""
        return self._alpha if self._galois is None else self._field(self._alpha)

    @property
    def roots(self):
        """The ``d - 1`` roots ``alpha^c, ..., alpha^(c+d-2)`` of the generator polynomial."""
        return self._wrap(self._roots.copy())

    @property
    def generator_poly(self):
        """
        The generator polynomial ``g(x)``: its coefficients, highest degree first (a ``galois.Poly``
        if the code was built on a galois field).
        """
        return self._poly(self._gen)

    @property
    def parity_check_poly(self):
        """The parity-check polynomial ``h(x) = (x^n - 1) / g(x)``, in the form of ``generator_poly``."""
        if self._h_poly is None:
            mul = self._gf._mul
            rem = np.zeros(self._n + 1, dtype=np.uint8)
            rem[0] = rem[-1] = 1
            for i in range(self._k + 1):
                rem[i + 1 : i + 1 + self._nr] ^= mul[rem[i]][self._gen[1:]]
            assert not rem[self._k + 1 :].any()
            self._h_poly = rem[: self._k + 1].copy()
        return self._poly(self._h_poly)

    def _poly(self, coeffs: np.ndarray):
        if self._galois is None:
            return coeffs.copy()
        return self._galois.Poly(coeffs.tolist(), field=self._field)

    @property
    def G(self):
        """The generator matrix with shape ``(k, n)``."""
        if self._G is None:
            n, k, nr = self._n, self._k, self._nr
            eye = np.eye(k, dtype=np.uint8)
            G = np.zeros((k, n), dtype=np.uint8)
            if self._systematic:
                G[:, :k] = eye
                _encode_range(_ro(eye), G, 0, k, nr, self._nw, False, self._t64, self._gt)
            else:
                for i in range(k):
                    G[i, i : i + nr + 1] = self._gen
            self._G = G
        return self._wrap(self._G.copy())

    @property
    def H(self):
        """The parity-check matrix with shape ``(n - k, n)``: ``H[j, i] = roots[j] ** (n - 1 - i)``."""
        if self._H is None:
            gf = self._gf
            e = gf._log[self._roots][:, None] * np.arange(self._n - 1, -1, -1)[None, :]
            self._H = gf._exp[e % (gf.order - 1)].astype(np.uint8)
        return self._wrap(self._H.copy())

    @property
    def is_primitive(self) -> bool:
        """Whether ``n = 2^m - 1``."""
        return self._n == self._gf.order - 1

    @property
    def is_narrow_sense(self) -> bool:
        """Whether ``c = 1``, i.e. the generator roots are ``alpha, ..., alpha^(d-1)``."""
        return self._c == 1

    @property
    def is_systematic(self) -> bool:
        """Whether codewords are the message with parity appended."""
        return self._systematic


def _rebuild(n, k, field, alpha, c, systematic, parallel) -> ReedSolomon:
    """Unpickling: the tables are rebuilt instead of stored."""
    return ReedSolomon(n, k, field=field, alpha=alpha, c=c, systematic=systematic, parallel=parallel)


def precompile() -> None:
    """
    Compiles every kernel now instead of on first use (about 15 seconds). Compiled code is cached
    on disk next to this file, or in ``NUMBA_CACHE_DIR``, so that is only needed once per machine.
    """
    for kwargs in ({"k": 247}, {"k": 191}, {"k": 247, "systematic": False}):
        rs = ReedSolomon(255, parallel=False, **kwargs)
        msg = np.zeros((8, rs.k), dtype=np.uint8)
        cw = rs.encode(msg)
        if rs.is_systematic:
            rs.encode(msg, output="parity")
        cw[:, 0] = 1
        rs.detect(cw)
        rs.decode(cw)
        rs.decode(cw, erasures=cw != 0, output="codeword")
