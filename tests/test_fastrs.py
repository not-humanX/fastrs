"""
Tests for fastrs.

Most tests compare fastrs with galois.ReedSolomon, the implementation it mirrors, word for word:
generator polynomials, codewords, decoded words, error counts, and what happens to words that
cannot be corrected. Those tests are skipped when galois is not installed. The known-answer
and round-trip tests need only fastrs.

Every comparison runs for GF(2^6), GF(2^7) and GF(2^8), and for c = 0 and c = 1 explicitly (the
parameter is the first consecutive root of the generator polynomial; c = 1 is the narrow-sense
default, c = 0 is what e.g. QR codes use).

    pytest                                        # a couple of minutes
    FASTRS_FUZZ_SECONDS=900 pytest -k random      # longer randomised comparison

galois' decoder needs about a millisecond per word that contains errors, which is what the
running time is spent on.
"""

import inspect
import math
import os
import pickle
import time

import numpy as np
import pytest

import fastrs

try:
    import galois
except ImportError:  # pragma: no cover
    galois = None

needs_galois = pytest.mark.skipif(galois is None, reason="galois is not installed")
GALOIS_HAS_ERASURES = galois is not None and "erasures" in inspect.signature(galois.ReedSolomon.decode).parameters
needs_galois_erasures = pytest.mark.skipif(
    not GALOIS_HAS_ERASURES, reason="this galois version has no erasure decoding to compare with"
)

ORDERS = [2**6, 2**7, 2**8]
CS = [0, 1]

# (n, k) per field order. Together they cover every code path: 1 to 4 state words in the
# register LFSR (up to 32 parity symbols), the byte-wise LFSR (more than 32), and lengths n
# that divide q - 1 without being equal to it.
CODES = {
    64: [(63, 59), (63, 55), (63, 47), (63, 31), (63, 12), (21, 15)],
    128: [(127, 121), (127, 119), (127, 111), (127, 95), (127, 64)],
    256: [(255, 251), (255, 247), (255, 239), (255, 223), (255, 222), (255, 191), (85, 65), (51, 43)],
}
ALL = [(q, n, k, c) for q in ORDERS for (n, k) in CODES[q] for c in CS]
ALL_IDS = [f"GF({q})-RS({n},{k})-c={c}" for (q, n, k, c) in ALL]

_pairs = {}


def pair(q, n, k, c, systematic=True):
    """(galois code, fastrs code) with identical parameters; galois' own default field if n = q - 1."""
    key = (q, n, k, c, systematic)
    if key not in _pairs:
        if n == q - 1:
            g = galois.ReedSolomon(n, k, c=c, systematic=systematic)
            f = fastrs.ReedSolomon(n, k, c=c, systematic=systematic)
        else:
            g = galois.ReedSolomon(n, k, field=galois.GF(q), c=c, systematic=systematic)
            f = fastrs.ReedSolomon(n, k, field=fastrs.GF(q), c=c, systematic=systematic)
        _pairs[key] = (g, f)
    return _pairs[key]


def rng_for(*key):
    """A generator seeded by the test's parameters: every run draws the same words."""
    return np.random.default_rng([int(x) for x in key])


def add_errors(rng, words, q, counts):
    """Adds counts[i] symbol errors (distinct positions, non-zero values) to row i, in place."""
    ns = words.shape[1]
    for i, ne in enumerate(counts):
        ne = min(int(ne), ns)
        pos = rng.choice(ns, ne, replace=False)
        words[i, pos] ^= rng.integers(1, q, ne, dtype=np.uint8)
    return words


def assert_decode_matches(g, f, received, erasures=None):
    """decode() of both libraries agrees in every output mode; returns the error counts."""
    kw = {} if erasures is None else {"erasures": erasures}
    gr = g.field(received)
    gd, gn = g.decode(gr, output="codeword", errors=True, **kw)
    fd, fn = f.decode(received, output="codeword", errors=True, **kw)
    assert np.array_equal(fn, gn), f"error counts differ: {fn} vs {gn}"
    assert np.array_equal(fd, np.asarray(gd)), "decoded codewords differ"
    assert fd.dtype == np.uint8 and fn.dtype == np.int64
    gm = g.decode(gr, **kw)
    fm, fn2 = f.decode(received, errors=True, **kw)
    assert np.array_equal(fm, np.asarray(gm)), "decoded messages differ"
    assert np.array_equal(fn2, gn)
    return fn


# ======================================================================================
# Known answers and properties that need no reference implementation
# ======================================================================================


def test_known_answer_c0_qr_code():
    """QR code 1-M "HELLO WORLD": RS(255, 245) shortened to (26, 16), c = 0, x^8+x^4+x^3+x^2+1."""
    rs = fastrs.ReedSolomon(255, 245, c=0)
    assert rs.field.irreducible_poly == 0x11D and rs.c == 0 and not rs.is_narrow_sense
    data = [32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17]
    parity = [196, 35, 39, 119, 235, 215, 231, 226, 93, 23]
    assert rs.generator_poly.tolist() == [1, 216, 194, 159, 111, 199, 94, 95, 113, 157, 193]
    assert rs.encode(data, output="parity").tolist() == parity
    assert rs.encode(data).tolist() == data + parity
    word = np.array(data + parity, dtype=np.uint8)
    word[[0, 7, 13, 20, 25]] ^= np.array([1, 200, 77, 5, 255], dtype=np.uint8)  # t = 5
    message, n_errors = rs.decode(word, errors=True)
    assert message.tolist() == data and n_errors == 5


def test_known_answer_c1_data_matrix():
    """Data Matrix ECC 200 "123456": RS(255, 250) shortened to (8, 3), c = 1, x^8+x^5+x^3+x^2+1."""
    rs = fastrs.ReedSolomon(255, 250, field=fastrs.GF(2**8, irreducible_poly=0x12D), c=1)
    assert rs.is_narrow_sense
    assert rs.encode([142, 164, 186]).tolist() == [142, 164, 186, 114, 25, 5, 88, 102]
    message, n_errors = rs.decode([142, 0, 186, 114, 25, 5, 88, 1], errors=True)
    assert message.tolist() == [142, 164, 186] and n_errors == 2


def test_known_answer_c1_galois_documentation_example():
    """The example on the galois.ReedSolomon documentation page: RS(15, 9) over GF(2^4)."""
    rs = fastrs.ReedSolomon(15, 9)
    assert repr(rs) == "<Reed-Solomon Code: [15, 9, 7] over GF(2^4)>"
    m = [3, 13, 14, 11, 7, 14, 6, 13, 10]
    c = rs.encode(m)
    assert c.tolist() == m + [14, 11, 0, 7, 0, 2]
    c[0] ^= 13
    dec_m, n = rs.decode(c, errors=True)
    assert dec_m.tolist() == m and n == 1


# Recorded from galois 0.4.12 for the message m_i = (7 i + 3) mod q: (n, k, c) -> (generator, parity).
REFERENCE = {
    (63, 55, 0): ([1, 58, 62, 28, 3, 11, 12, 1, 28], [44, 56, 30, 5, 28, 0, 22, 33]),
    (63, 55, 1): ([1, 55, 61, 37, 48, 47, 20, 6, 22], [30, 40, 33, 25, 21, 6, 7, 2]),
    (127, 119, 0): ([1, 118, 6, 81, 4, 116, 29, 126, 51], [62, 55, 38, 69, 108, 111, 73, 68]),
    (127, 119, 1): ([1, 101, 24, 37, 64, 124, 62, 49, 96], [105, 86, 46, 17, 118, 100, 100, 74]),
    (255, 247, 0): ([1, 255, 11, 81, 54, 239, 173, 200, 24], [72, 125, 167, 89, 11, 182, 183, 37]),
    (255, 247, 1): ([1, 227, 44, 178, 71, 172, 8, 224, 37], [101, 73, 145, 39, 184, 246, 209, 186]),
}


@pytest.mark.parametrize("n,k,c", list(REFERENCE), ids=[f"RS({n},{k})-c={c}" for (n, k, c) in REFERENCE])
def test_recorded_vectors_c0_and_c1(n, k, c):
    generator, parity = REFERENCE[(n, k, c)]
    rs = fastrs.ReedSolomon(n, k, c=c)
    msg = [(7 * i + 3) % (n + 1) for i in range(k)]
    assert rs.c == c and rs.generator_poly.tolist() == generator
    assert rs.encode(msg, output="parity").tolist() == parity


@pytest.mark.parametrize("q", ORDERS)
@pytest.mark.parametrize("c", CS)
def test_every_single_and_double_error_is_corrected(q, c):
    """Exhaustive over positions (and, for single errors, values) for a t = 2 code."""
    n = q - 1
    rs = fastrs.ReedSolomon(n, n - 4, c=c)
    rng = rng_for(q, c, 1)
    msg = rng.integers(0, q, n - 4, dtype=np.uint8)
    cw = rs.encode(msg)
    pos, val = np.meshgrid(np.arange(n), np.arange(1, q), indexing="ij")
    words = np.repeat(cw[None, :], pos.size, axis=0)
    words[np.arange(pos.size), pos.ravel()] ^= val.ravel().astype(np.uint8)
    dec, n_err = rs.decode(words, errors=True)
    assert (dec == msg).all() and (n_err == 1).all()
    i, j = np.triu_indices(n, 1)
    words = np.repeat(cw[None, :], i.size, axis=0)
    words[np.arange(i.size), i] ^= rng.integers(1, q, i.size, dtype=np.uint8)
    words[np.arange(i.size), j] ^= rng.integers(1, q, i.size, dtype=np.uint8)
    for closed_form in (True, False):  # closed-form root finding and the general search
        rs._closed_form = closed_form
        dec, n_err = rs.decode(words, errors=True)
        assert (dec == msg).all() and (n_err == 2).all()
    assert rs.detect(words).all() and not rs.detect(cw)


@pytest.mark.parametrize("q,n,k,c", ALL, ids=ALL_IDS)
def test_round_trip_errors_and_erasures(q, n, k, c):
    """Up to t errors, and any v errors plus u erasures with 2 v + u <= d - 1, are corrected."""
    rs = fastrs.ReedSolomon(n, k, field=fastrs.GF(q), c=c)
    rng = rng_for(q, n, k, c, 2)
    nr, t = n - k, (n - k) // 2
    count = 60
    msg = rng.integers(0, q, (count, k), dtype=np.uint8)
    cw = rs.encode(msg)
    assert np.array_equal(cw[:, :k], msg) and not rs.detect(cw).any()
    n_err = rng.integers(0, t + 1, count)
    received = add_errors(rng, cw.copy(), q, n_err)
    dec, found = rs.decode(received, errors=True)
    assert np.array_equal(dec, msg) and np.array_equal(found, n_err)
    assert np.array_equal(rs.decode(received, output="codeword"), cw)
    assert np.array_equal(rs.detect(received), n_err > 0)

    received = cw.copy()
    erasures = np.zeros(cw.shape, dtype=bool)
    n_err = np.zeros(count, dtype=np.int64)
    for i in range(count):
        u = int(rng.integers(0, nr + 1))
        v = int(rng.integers(0, (nr - u) // 2 + 1))
        pos = rng.choice(n, u + v, replace=False)
        erasures[i, pos[:u]] = True
        received[i, pos[:u]] = rng.integers(0, q, u, dtype=np.uint8)  # anything, including the truth
        received[i, pos[u:]] ^= rng.integers(1, q, v, dtype=np.uint8)
        n_err[i] = v
    dec, found = rs.decode(received, erasures=erasures, errors=True)
    assert np.array_equal(dec, msg) and np.array_equal(found, n_err)
    assert np.array_equal(rs.decode(received, erasures=erasures, output="codeword"), cw)


def test_too_many_erasures_and_no_parity():
    rs = fastrs.ReedSolomon(63, 59)
    cw = rs.encode(np.arange(59, dtype=np.uint8))
    erasures = np.zeros(63, dtype=bool)
    erasures[:5] = True  # d - 1 = 4
    dec, n = rs.decode(cw, erasures=erasures, output="codeword", errors=True)
    assert n == -1 and np.array_equal(dec, cw)
    full = fastrs.ReedSolomon(63, 63)  # d = 1: nothing to check, nothing to correct
    word = np.arange(63, dtype=np.uint8)
    assert np.array_equal(full.encode(word), word) and full.encode(word, output="parity").shape == (0,)
    assert full.decode(word, errors=True)[1] == 0 and not full.detect(word)
    assert full.decode(word, erasures=word == 3, errors=True)[1] == -1


@pytest.mark.parametrize(
    "q,n,k,c", [(64, 63, 47, 0), (128, 127, 111, 1), (256, 255, 223, 0), (256, 255, 191, 1), (256, 85, 65, 0), (256, 255, 1, 1)]
)
def test_lookup_tables_are_exact(q, n, k, c):
    """Every entry of the shifted-sequence tables against the multiplication table."""
    rs = fastrs.ReedSolomon(n, k, field=fastrs.GF(q), c=c)
    gf, nr = rs.field, n - k
    mul, flat, off = gf._mul, rs._flat, rs._off
    elements = np.arange(256)[:, None]
    roots = rs.roots.astype(np.int64)
    powers = np.ones((nr, nr), dtype=np.uint8)  # powers[i, l] = roots[l] ** (nr - 1 - i)
    for i in range(nr - 2, -1, -1):
        powers[i] = mul[powers[i + 1], roots]
    for i in range(nr):  # remainder -> syndromes
        assert np.array_equal(flat[off[i][:, None] + np.arange(nr)], mul[elements, powers[i][None, :]])
    alpha_inv = int(gf._inv[rs.alpha])
    seq = np.ones(n, dtype=np.uint8)  # seq[p] = alpha ** (-j p)
    step = np.ones(n, dtype=np.uint8)  # step[p] = alpha ** (-p)
    for p in range(1, n):
        step[p] = mul[step[p - 1], alpha_inv]
    for j in range(1, nr):  # coefficient of x^j -> its value at every position
        seq = mul[seq, step]
        assert np.array_equal(flat[off[nr + j - 1][:, None] + np.arange(n)], mul[elements, seq[None, :]])
    assert off.shape == (max(0, 2 * nr - 1), 256)
    assert not flat[: ((n + 63) & ~63) + 64].any()  # offset 0, the row of the element 0, is all zeros


def test_input_validation():
    rs = fastrs.ReedSolomon(63, 55)
    cw = rs.encode(np.zeros(55, dtype=np.uint8))
    with pytest.raises(ValueError):
        rs.encode([1, 2, 64])  # not an element of GF(64)
    with pytest.raises(ValueError):
        rs.encode([-1, 2])
    with pytest.raises(TypeError):
        rs.encode([1.0, 2.0])
    with pytest.raises(TypeError):
        rs.decode(cw.astype(float))  # galois would silently truncate
    with pytest.raises(ValueError):
        rs.decode(cw.astype(np.int64) + 256)  # galois would silently wrap
    with pytest.raises(ValueError):
        rs.encode(np.zeros(56, dtype=np.uint8))
    with pytest.raises(ValueError):
        rs.encode(np.zeros((2, 2, 5), dtype=np.uint8))
    with pytest.raises(ValueError):
        rs.decode(np.zeros(8, dtype=np.uint8))  # shorter than n - k + 1
    with pytest.raises(ValueError):
        rs.decode(cw, erasures=[True, False])
    with pytest.raises(ValueError):
        rs.encode([1], output="message")
    with pytest.raises(ValueError):
        rs.decode(cw, output="parity")
    with pytest.raises(ValueError):
        fastrs.ReedSolomon(63, 55, systematic=False).encode([1], output="parity")
    for bad in (dict(n=63), dict(n=63, k=55, d=10), dict(n=63, k=0), dict(n=63, k=64), dict(n=63, k=55, c=-1),
                dict(n=62, k=50), dict(n=255, k=223, alpha=8), dict(n=255, k=223, alpha=0), dict(n=511, k=500)):  # fmt: skip
        with pytest.raises(ValueError):
            fastrs.ReedSolomon(**bad)
    with pytest.raises(ValueError):
        fastrs.GF(2**8, irreducible_poly=0x11C)  # reducible
    with pytest.raises(ValueError):
        fastrs.GF(2**8, irreducible_poly=0x11B, primitive_element=2)  # 2 is not primitive there
    with pytest.raises(ValueError):
        fastrs.GF(2**9)
    with pytest.raises(TypeError):
        fastrs.ReedSolomon(63, 55, field="GF(64)")
    # galois raises on these too, and accepts anything integer-like that is in range:
    assert rs.encode(np.arange(55, dtype=np.int64)).dtype == np.uint8
    assert rs.encode(np.arange(55)[::-1].astype(">u2")).tolist() == rs.encode(list(range(54, -1, -1))).tolist()


def test_shapes_types_and_empty_batches():
    rs = fastrs.ReedSolomon(127, 119)
    msg = np.arange(119, dtype=np.uint8)
    cw = rs.encode(msg)
    assert cw.shape == (127,) and rs.encode(msg[None, :]).shape == (1, 127)
    dec, n = rs.decode(cw, errors=True)
    assert dec.shape == (119,) and type(n) is int and n == 0
    dec, n = rs.decode(cw[None, :], errors=True)
    assert dec.shape == (1, 119) and n.shape == (1,) and n.dtype == np.int64
    assert rs.detect(cw) is False and rs.detect(cw[None, :]).dtype == np.bool_
    assert rs.encode(np.zeros((0, 119), dtype=np.uint8)).shape == (0, 127)
    assert rs.decode(np.zeros((0, 127), dtype=np.uint8)).shape == (0, 119)
    assert rs.detect(np.zeros((0, 127), dtype=np.uint8)).shape == (0,)
    read_only = np.frombuffer(cw.tobytes(), dtype=np.uint8)  # not writable, as from a file
    strided = np.zeros((3, 254), dtype=np.uint8)
    strided[:, ::2] = cw
    assert np.array_equal(rs.decode(read_only), msg) and np.array_equal(rs.decode(strided[:, ::2]), [msg] * 3)
    cw[3] ^= 1
    rs.decode(cw)
    assert cw[3] == msg[3] ^ 1  # inputs are never modified


def test_threads_give_identical_results():
    rs = fastrs.ReedSolomon(255, 239, c=0)
    rng = rng_for(3)
    msg = rng.integers(0, 256, (3000, 239), dtype=np.uint8)
    rs.parallel = False
    cw = rs.encode(msg)
    received = add_errors(rng, cw.copy(), 256, rng.integers(0, 12, 3000))
    erasures = rng.random(cw.shape) < 0.01
    serial = (rs.decode(received, errors=True), rs.decode(received, erasures=erasures, errors=True), rs.detect(received))
    before = fastrs.get_num_threads()
    try:
        fastrs.set_num_threads(4)
        rs.parallel = True
        assert np.array_equal(rs.encode(msg), cw)
        threaded = (rs.decode(received, errors=True), rs.decode(received, erasures=erasures, errors=True), rs.detect(received))
    finally:
        fastrs.set_num_threads(None)
    assert fastrs.get_num_threads() == before
    for a, b in zip(serial[:2], threaded[:2]):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert np.array_equal(serial[2], threaded[2])


def test_pickle():
    rs = fastrs.ReedSolomon(255, 223, c=0, systematic=False, parallel=False)
    clone = pickle.loads(pickle.dumps(rs))
    msg = np.arange(223, dtype=np.uint8)
    assert np.array_equal(clone.encode(msg), rs.encode(msg))
    assert (clone.c, clone.is_systematic, clone.parallel) == (0, False, False)


# ======================================================================================
# Against galois
# ======================================================================================


@needs_galois
@pytest.mark.parametrize("m", range(2, 9))
def test_default_fields_match_galois(m):
    q, n = 2**m, 2**m - 1
    g, f = galois.ReedSolomon(n, n - 2), fastrs.ReedSolomon(n, n - 2)
    assert f.field.irreducible_poly == int(g.field.irreducible_poly) == int(galois.matlab_primitive_poly(2, m))
    assert f.field.primitive_element == int(g.field.primitive_element) and f.alpha == int(g.alpha)
    GF = galois.GF(q)
    assert fastrs.GF(q).irreducible_poly == int(GF.irreducible_poly)
    assert fastrs.GF(q).primitive_element == int(GF.primitive_element)


@needs_galois
@pytest.mark.parametrize("m", [6, 7, 8])
def test_primitive_element_of_every_irreducible_polynomial(m):
    """galois picks the smallest primitive element; so must fastrs.GF, for every possible field."""
    for poly in galois.irreducible_polys(2, m):
        GF = galois.GF(2**m, irreducible_poly=poly)
        assert fastrs.GF(2**m, irreducible_poly=int(poly)).primitive_element == int(GF.primitive_element)


@needs_galois
@pytest.mark.parametrize("q,n,k,c", ALL, ids=ALL_IDS)
@pytest.mark.parametrize("systematic", [True, False], ids=["systematic", "non-systematic"])
def test_code_parameters_match_galois(q, n, k, c, systematic):
    g, f = pair(q, n, k, c, systematic)
    assert (f.n, f.k, f.d, f.t, f.c) == (g.n, g.k, g.d, g.t, g.c) and f.c == c
    assert (f.is_primitive, f.is_narrow_sense, f.is_systematic) == (g.is_primitive, g.is_narrow_sense, g.is_systematic)
    assert f.is_narrow_sense == (c == 1)
    assert f.alpha == int(g.alpha)
    assert np.array_equal(f.roots, np.asarray(g.roots))
    assert np.array_equal(f.generator_poly, np.asarray(g.generator_poly.coeffs))
    assert np.array_equal(f.parity_check_poly, np.asarray(g.parity_check_poly.coeffs))
    assert np.array_equal(f.G, np.asarray(g.G)) and np.array_equal(f.H, np.asarray(g.H))
    assert repr(f) == repr(g) and str(f) == str(g)


@needs_galois
@pytest.mark.parametrize("q,n,k,c", ALL, ids=ALL_IDS)
@pytest.mark.parametrize("systematic", [True, False], ids=["systematic", "non-systematic"])
def test_encode_matches_galois(q, n, k, c, systematic):
    g, f = pair(q, n, k, c, systematic)
    rng = rng_for(q, n, k, c, systematic, 10)
    for ks in sorted({k, 1, max(1, k - 1), max(1, k - 7), max(1, k // 2), int(rng.integers(1, k + 1))}):
        msg = rng.integers(0, q, (9, ks), dtype=np.uint8)  # ks < k: the shortened code
        expected = np.asarray(g.encode(g.field(msg)))
        got = f.encode(msg)
        assert got.dtype == np.uint8 and np.array_equal(got, expected)
        assert np.array_equal(f.encode(msg[0]), expected[0])
        assert np.array_equal(f.encode(msg.tolist()), expected)
        if systematic:
            parity = np.asarray(g.encode(g.field(msg), output="parity"))
            assert np.array_equal(f.encode(msg, output="parity"), parity)
            assert np.array_equal(f.encode(msg[0], output="parity"), parity[0])


@needs_galois
@pytest.mark.parametrize("q,n,k,c", ALL, ids=ALL_IDS)
def test_decode_correctable_matches_galois(q, n, k, c):
    """0 .. t errors per word: both decoders return the message and the same error count."""
    g, f = pair(q, n, k, c)
    rng = rng_for(q, n, k, c, 20)
    t = g.t
    counts = np.concatenate([np.arange(t + 1), rng.integers(0, t + 1, 12), [0, 1, 1, 2 if t >= 2 else t, t, t]])
    msg = rng.integers(0, q, (counts.size, k), dtype=np.uint8)
    received = add_errors(rng, f.encode(msg), q, counts)
    found = assert_decode_matches(g, f, received)
    assert np.array_equal(found, counts) and np.array_equal(f.decode(received), msg)
    assert np.array_equal(f.detect(received), g.detect(g.field(received)))
    one = f.decode(received[-1], errors=True)
    ref = g.decode(g.field(received[-1]), errors=True)
    assert np.array_equal(one[0], np.asarray(ref[0])) and one[1] == ref[1] == t


@needs_galois
@pytest.mark.parametrize("q,n,k,c", ALL, ids=ALL_IDS)
def test_decode_beyond_capacity_matches_galois(q, n, k, c):
    """
    More than t errors, bursts and pure noise. Here the decoders either give up (-1, word passed
    through) or land on a wrong codeword; fastrs has to do the very same thing as galois.
    """
    g, f = pair(q, n, k, c)
    rng = rng_for(q, n, k, c, 30)
    nr, t = n - k, g.t
    counts = np.concatenate([np.arange(t + 1, min(n, nr + 3) + 1), rng.integers(t + 1, min(n, nr + 3) + 1, 20)])
    msg = rng.integers(0, q, (counts.size, k), dtype=np.uint8)
    received = add_errors(rng, f.encode(msg), q, counts)
    noise = rng.integers(0, q, (24, n), dtype=np.uint8)
    sparse = np.zeros((16, n), dtype=np.uint8)  # low-weight words: far from any codeword but 0
    add_errors(rng, sparse, q, rng.integers(1, t + 3, 16))
    bursts = f.encode(rng.integers(0, q, (12, k), dtype=np.uint8))
    for row in bursts:
        length = int(rng.integers(t + 1, min(n, nr + 2) + 1))
        start = int(rng.integers(0, n - length + 1))
        row[start : start + length] ^= rng.integers(0, q, length, dtype=np.uint8)
    words = np.concatenate([received, noise, sparse, bursts])
    found = assert_decode_matches(g, f, words)
    f._closed_form = False
    try:
        assert np.array_equal(f.decode(words, errors=True)[1], found)
    finally:
        f._closed_form = True
    assert np.array_equal(f.detect(words), g.detect(g.field(words)))
    if nr >= 4:
        assert (found < 0).any(), "expected at least one word both decoders give up on"


@needs_galois
@needs_galois_erasures
@pytest.mark.parametrize("q,n,k,c", ALL, ids=ALL_IDS)
def test_decode_erasures_matches_galois(q, n, k, c):
    """Erasures alone and mixed with errors, inside and outside of 2 v + u <= d - 1."""
    g, f = pair(q, n, k, c)
    rng = rng_for(q, n, k, c, 40)
    nr = n - k
    count = 64
    msg = rng.integers(0, q, (count, k), dtype=np.uint8)
    received = f.encode(msg)
    erasures = np.zeros(received.shape, dtype=bool)
    for i in range(count):
        kind = i % 8
        if kind == 7:  # flags on pure noise
            received[i] = rng.integers(0, q, n, dtype=np.uint8)
            erasures[i, rng.choice(n, int(rng.integers(0, nr + 1)), replace=False)] = True
            continue
        u = int(rng.integers(0, min(n, nr + 2) + 1)) if kind < 6 else nr  # up to and past d - 1
        if kind == 0:
            v = 0
        elif kind < 5:
            v = int(rng.integers(0, max(0, (nr - u) // 2) + 1))  # within the bound
        else:
            v = max(0, (nr - u) // 2) + int(rng.integers(1, 3))  # past it
        pos = rng.choice(n, min(n, u + v), replace=False)
        erasures[i, pos[:u]] = True
        if kind != 1:  # kind 1: flagged symbols that are in fact correct
            received[i, pos[:u]] ^= rng.integers(0, q, min(u, pos.size), dtype=np.uint8)
        received[i, pos[u:]] ^= rng.integers(1, q, pos.size - min(u, pos.size), dtype=np.uint8)
    found = assert_decode_matches(g, f, received, erasures)
    assert (found >= 0).any()
    one = f.decode(received[3], erasures=erasures[3], output="codeword", errors=True)
    ref = g.decode(g.field(received[3]), erasures=erasures[3], output="codeword", errors=True)
    assert np.array_equal(one[0], np.asarray(ref[0])) and one[1] == ref[1]
    # an integer mask means the same as a boolean one, and no mask the same as an empty one
    assert np.array_equal(f.decode(received, erasures=erasures.astype(np.int8) * 5), f.decode(received, erasures=erasures))
    assert np.array_equal(f.decode(received, erasures=np.zeros_like(erasures)), f.decode(received))


@needs_galois
@pytest.mark.parametrize("q,n,k,c", ALL, ids=ALL_IDS)
def test_shortened_decode_matches_galois(q, n, k, c):
    """Shortened codes: a locator root that falls in the removed part must be a failure."""
    g, f = pair(q, n, k, c)
    rng = rng_for(q, n, k, c, 50)
    nr, t = n - k, g.t
    lengths = sorted({nr + 1, nr + 2, n - 1, max(nr + 1, n // 2), int(rng.integers(nr + 1, n + 1))})
    for ns in lengths:
        ks = ns - nr
        counts = np.concatenate([np.arange(0, min(ns, nr + 2) + 1), rng.integers(0, min(ns, t + 2) + 1, 10)])
        msg = rng.integers(0, q, (counts.size, ks), dtype=np.uint8)
        received = add_errors(rng, f.encode(msg), q, counts)
        words = np.concatenate([received, rng.integers(0, q, (8, ns), dtype=np.uint8)])
        assert_decode_matches(g, f, words)
        assert np.array_equal(f.detect(words), g.detect(g.field(words)))
        if GALOIS_HAS_ERASURES:
            erasures = rng.random(words.shape) < min(0.5, 0.6 * nr / ns)
            assert_decode_matches(g, f, words, erasures)


@needs_galois
@pytest.mark.parametrize("q,n,k,c", ALL, ids=ALL_IDS)
def test_non_systematic_decode_matches_galois(q, n, k, c):
    g, f = pair(q, n, k, c, systematic=False)
    rng = rng_for(q, n, k, c, 60)
    nr, t = n - k, g.t
    for ks in sorted({k, max(1, k - 3)}):
        counts = np.concatenate([np.arange(0, min(ks + nr, nr + 2) + 1), rng.integers(0, t + 1, 8)])
        msg = rng.integers(0, q, (counts.size, ks), dtype=np.uint8)
        codewords = f.encode(msg)
        assert np.array_equal(codewords, np.asarray(g.encode(g.field(msg))))
        received = add_errors(rng, codewords.copy(), q, counts)
        found = assert_decode_matches(g, f, received)
        ok = counts <= t
        assert np.array_equal(found[ok], counts[ok]) and np.array_equal(f.decode(received)[ok], msg[ok])
        if GALOIS_HAS_ERASURES:
            assert_decode_matches(g, f, received, rng.random(received.shape) < 0.05)


@needs_galois
@pytest.mark.parametrize("q", ORDERS)
@pytest.mark.parametrize("c", [2, 3, 7, 112, 254, 255, 256, 300])
def test_other_values_of_c_match_galois(q, c):
    n = q - 1
    k = n - 10
    g, f = pair(q, n, k, c)
    assert np.array_equal(f.generator_poly, np.asarray(g.generator_poly.coeffs)) and f.c == g.c == c
    rng = rng_for(q, c, 70)
    counts = np.concatenate([np.arange(0, 13), rng.integers(0, 8, 12)])
    msg = rng.integers(0, q, (counts.size, k), dtype=np.uint8)
    codewords = f.encode(msg)
    assert np.array_equal(codewords, np.asarray(g.encode(g.field(msg))))
    words = np.concatenate([add_errors(rng, codewords, q, counts), rng.integers(0, q, (6, n), dtype=np.uint8)])
    assert_decode_matches(g, f, words)
    if GALOIS_HAS_ERASURES:
        assert_decode_matches(g, f, words, rng.random(words.shape) < 0.03)


@needs_galois
@pytest.mark.parametrize("c", CS)
@pytest.mark.parametrize(
    "q,poly,prim,n,k",
    [
        (256, 0x11B, None, 255, 239),  # the AES polynomial is not primitive: the generator is 3, not 2
        (256, 0x11B, 6, 85, 71),
        (256, 0x12D, None, 51, 41),
        (256, 0x187, 0xAD, 255, 205),  # the CCSDS polynomial with a primitive element other than x
        (128, 0x83, None, 127, 99),
        (128, 0xE5, 0x51, 127, 115),
        (64, 0x5B, None, 9, 5),
        (64, 0x6D, None, 63, 41),
        (64, 0x57, None, 63, 51),  # not primitive either
    ],
)
def test_galois_fields_and_custom_alpha(q, poly, prim, n, k, c):
    """A galois field class as `field`: same code, and results come back as galois arrays."""
    kw = {} if prim is None else {"primitive_element": prim}
    GF = galois.GF(q, irreducible_poly=poly, **kw)
    rng = rng_for(q, poly, n, k, c, 80)
    base = GF.primitive_root_of_unity(n)
    for alpha in (None, int(base ** int(rng.choice([j for j in range(2, n) if math.gcd(j, n) == 1])))):
        g = galois.ReedSolomon(n, k, field=GF, alpha=alpha, c=c)
        f = fastrs.ReedSolomon(n, k, field=GF, alpha=alpha, c=c)
        own = fastrs.ReedSolomon(n, k, field=fastrs.GF(q, poly, prim), alpha=alpha, c=c)
        assert f.field is GF and type(f.alpha) is GF and f.alpha == g.alpha and own.alpha == int(g.alpha)
        assert f.generator_poly == g.generator_poly and f.parity_check_poly == g.parity_check_poly
        assert type(f.G) is GF and np.array_equal(f.G, g.G) and np.array_equal(f.H, g.H)
        assert type(f.roots) is GF and np.array_equal(f.roots, g.roots)
        msg = GF.Random((40, k), seed=int(rng.integers(1 << 30)))
        codewords = f.encode(msg)
        assert type(codewords) is GF and np.array_equal(codewords, g.encode(msg))
        assert np.array_equal(own.encode(np.asarray(msg)), np.asarray(codewords)) and type(own.encode(msg)) is np.ndarray
        received = GF(add_errors(rng, np.array(codewords), q, rng.integers(0, g.t + 3, 40)))
        dec, found = f.decode(received, errors=True)
        ref, expected = g.decode(received, errors=True)
        assert type(dec) is GF and np.array_equal(dec, ref) and np.array_equal(found, expected)
        assert np.array_equal(own.decode(np.asarray(received)), np.asarray(ref))
        assert np.array_equal(f.detect(received), g.detect(received))
        assert type(f.decode(received[0])) is GF


def _random_code(rng):
    """Random field, length, dimension, c, alpha and systematic flag, as arguments for both libraries."""
    m = int(rng.choice([6, 7, 8, 8]))
    q = 2**m
    kind = int(rng.integers(0, 3))
    if kind == 0:
        field, n = None, q - 1
    else:
        polys = [int(p) for p in galois.irreducible_polys(2, m)]
        field = galois.GF(q, irreducible_poly=polys[int(rng.integers(0, 3))])  # few fields: each costs JIT time
        divisors = [d for d in range(3, q) if (q - 1) % d == 0]
        n = int(rng.choice(divisors)) if rng.random() < 0.4 else q - 1
    nr = int(rng.integers(0, min(n - 1, 40) + 1)) if rng.random() < 0.8 else int(rng.integers(0, n))
    kw = dict(c=int(rng.choice([0, 1, 0, 1, 2, n - 1, n + 3, 112])), systematic=bool(rng.random() < 0.75))
    if field is not None:
        kw["field"] = field
        if rng.random() < 0.4:
            j = int(rng.choice([j for j in range(1, n) if math.gcd(j, n) == 1]))
            kw["alpha"] = int(field.primitive_root_of_unity(n) ** j)
    return n, n - nr, kw


@needs_galois
def test_random_codes_match_galois():
    """
    Randomised comparison over codes and received words, for FASTRS_FUZZ_SECONDS (default 20).
    """
    budget = float(os.environ.get("FASTRS_FUZZ_SECONDS", "20"))
    rng = np.random.default_rng(int(os.environ.get("FASTRS_FUZZ_SEED", "2024")))
    deadline = time.monotonic() + budget
    n_codes = 0
    while time.monotonic() < deadline or n_codes < 3:
        n, k, kw = _random_code(rng)
        g = galois.ReedSolomon(n, k, **kw)
        f = fastrs.ReedSolomon(n, k, **kw)
        q, nr = g.field.order, n - k
        if "field" in kw:  # built on a galois field: polynomials are galois.Poly objects
            assert f.generator_poly == g.generator_poly
        else:
            assert np.array_equal(f.generator_poly, np.asarray(g.generator_poly.coeffs))
        for ns in {n, int(rng.integers(nr + 1, n + 1))}:
            count = 48
            msg = rng.integers(0, q, (count, ns - nr), dtype=np.uint8)
            codewords = np.array(f.encode(msg))
            assert np.array_equal(codewords, np.asarray(g.encode(g.field(msg)))), (n, k, kw)
            words = add_errors(rng, codewords, q, rng.integers(0, min(ns, nr + 2) + 1, count))
            words[::7] = rng.integers(0, q, (len(words[::7]), ns), dtype=np.uint8)
            erasures = rng.random(words.shape) < rng.choice([0.0, 0.02, 0.1, 0.5])
            for mask in [None, erasures] if GALOIS_HAS_ERASURES else [None]:
                kws = {} if mask is None else {"erasures": mask}
                expected = g.decode(g.field(words), output="codeword", errors=True, **kws)
                got = f.decode(words, output="codeword", errors=True, **kws)
                assert np.array_equal(got[1], expected[1]), (n, k, kw, ns)
                assert np.array_equal(np.asarray(got[0]), np.asarray(expected[0])), (n, k, kw, ns)
                assert np.array_equal(np.asarray(f.decode(words, **kws)), np.asarray(g.decode(g.field(words), **kws)))
        n_codes += 1
