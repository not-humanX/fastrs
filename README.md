# fastrs

A Reed-Solomon codec in Python + Numba with the interface of
[`galois.ReedSolomon`](https://mhostetter.github.io/galois/latest/api/galois.ReedSolomon/) and the
same output, for codes over GF(2^6), GF(2^7) and GF(2^8).

| File | |
|---|---|
| `src/fastrs.py` | the module (needs only NumPy and Numba) |
| `tests/test_fastrs.py` | tests; most compare against galois, word for word |
| `environment.yml` | conda environment with everything needed to run the tests and benchmark |
| `benchmarks/bench_fastrs.py` | benchmark, with galois and reedsolo alongside if they are installed |

## Install

```
pip install fastrs                  # from PyPI, once published
pip install git+https://github.com/not-humanX/fastrs   # straight from GitHub
```

The module itself needs only NumPy and Numba. For development, clone the repository and run
`pip install -e ".[test]"` (adds pytest and galois) or `pip install -e ".[bench]"` (adds galois and
reedsolo). `conda env create -f environment.yml` sets up the same thing with conda.

## Use

```python
import numpy as np
from fastrs import ReedSolomon

rs = ReedSolomon(255, 223)                 # same arguments as galois.ReedSolomon
msg = np.random.default_rng(0).integers(0, 256, (1000, 223), dtype=np.uint8)
cw = rs.encode(msg)                        # (1000, 255) uint8; rs.encode(msg, output="parity") also works
cw[:, 17] ^= 0x5A
dec, n_err = rs.decode(cw, errors=True)    # n_err: errors corrected per word, -1 = not correctable
assert np.array_equal(dec, msg) and (n_err == 1).all()
rs.detect(cw)                              # True where a word is not a codeword
```

Everything `galois.ReedSolomon` takes is accepted with the same meaning:
`ReedSolomon(n, k=None, d=None, field=None, alpha=None, c=1, systematic=True)`,
`encode(message, output="codeword")`, `detect(codeword)`,
`decode(codeword, erasures=None, output="message", errors=False)`, and the properties `n`, `k`,
`d`, `t`, `c`, `alpha`, `roots`, `field`, `generator_poly`, `parity_check_poly`, `G`, `H`,
`is_primitive`, `is_narrow_sense`, `is_systematic`.

- **`c`** is the first consecutive root: the generator has roots `alpha^c .. alpha^(c+d-2)`.
  `c=1` is the default; `c=0` is what QR codes and DVB use. Any `c >= 0` works.
- **Shortened codes**: pass fewer than `k` message symbols to `encode`, fewer than `n` to `decode`.
- **Erasures**: `decode(cw, erasures=mask)` with a boolean mask of the same shape.
- **Fields**: `field=None` picks GF(2^m) from `n` with MATLAB's primitive polynomial, as galois
  does (`x^6+x+1`, `x^7+x^3+1`, `x^8+x^4+x^3+x^2+1`). Otherwise pass `fastrs.GF(2**8,
  irreducible_poly=0x11B)` or a `galois.GF(...)` class. As in galois, `GF(2**6)` and `GF(2**7)`
  without a polynomial are *not* those default fields: they use the Conway polynomials.

Drop-in use next to galois: build the code on a galois field and results come back as galois
arrays, `generator_poly` as a `galois.Poly`.

```python
GF = galois.GF(2**8)
rs = fastrs.ReedSolomon(255, 223, field=GF, c=0)     # instead of galois.ReedSolomon(...)
type(rs.encode(GF.Random(223))) is GF                # True
```

## Speed

Microseconds per codeword on one thread, and how many times faster that is than galois 0.4.12
(2-core 2.1 GHz Xeon VM, batches of 20,000 words; timings vary by 10 to 20% between runs).
`python benchmarks/bench_fastrs.py` benchmarks RS(255,223), (255,239), (127,111) and (63,47), all with the default c = 1, on your machine. (The two c=0 columns of the table above were measured earlier, before the benchmark dropped its `c` option.)

| | RS(255,223), c=1 | RS(255,239), c=0 | RS(127,111), c=1 | RS(63,47), c=0 |
|---|--:|--:|--:|--:|
| encode | 0.42 (32x) | 0.31 (21x) | 0.15 (21x) | 0.08 (19x) |
| detect | 0.32 (32x) | 0.27 (24x) | 0.16 (24x) | 0.09 (21x) |
| decode, no errors | 0.44 (75x) | 0.33 (68x) | 0.19 (63x) | 0.12 (80x) |
| decode, 1 error | 0.86 (1700x) | 0.66 (2100x) | 0.41 (1300x) | 0.40 (910x) |
| decode, t errors | 1.93 (910x) | 1.17 (1300x) | 0.81 (1000x) | 0.55 (810x) |
| decode, erasures + errors | 2.60 (600x) | 1.56 (810x) | 1.12 (730x) | 0.91 (570x) |
| decode, random words | 1.27 (910x) | 0.83 (1500x) | 0.75 (840x) | 0.61 (610x) |

### Against reedsolo (GF(2^8))

[`reedsolo`](https://pypi.org/project/reedsolo/) 1.7.0 is a pure-Python codec for GF(2^8) (and
smaller fields), so it is compared on the codes with n = 255 only. It handles one word per call,
so the benchmark loops over the batch in Python. The codec is built as
`RSCodec(n - k, nsize=n, fcr=1, prim=0x11d, generator=2)`, which is the same code as
`fastrs.ReedSolomon(n, k)`: fastrs and galois both default to c = 1, while reedsolo defaults to
`fcr=0`, so `fcr=1` is set explicitly. The benchmark checks that encoding, `check` (reedsolo's
equivalent of `detect`) and decoding, with and without erasures, give the same results before it
times anything. Microseconds per codeword on one thread (1 core of a 2.3 GHz Xeon VM, batches of
20,000 words for fastrs, 200 to 2000 for reedsolo), and the ratio:

| | RS(255,223) | RS(255,239) |
|---|--:|--:|
| | fastrs / reedsolo | fastrs / reedsolo |
| encode | 0.46 / 613 (1300x) | 0.34 / 323 (960x) |
| detect | 0.45 / 819 (1800x) | 0.31 / 429 (1400x) |
| decode, no errors | 0.47 / 849 (1800x) | 0.37 / 408 (1100x) |
| decode, 1 error | 0.95 / 1830 (1900x) | 0.78 / 925 (1200x) |
| decode, t errors | 2.06 / 2703 (1300x) | 1.33 / 1225 (920x) |
| decode, erasures + errors | 2.58 / 2507 (970x) | 1.50 / 1158 (770x) |
| decode, random words | 1.84 / 1466 (800x) | 1.17 / 721 (620x) |

reedsolo raises `ReedSolomonError` for a word it cannot correct (that cost is inside the
"random words" row), and for random words the two decoders may miscorrect differently, so that
row is timed but not compared. `python benchmarks/bench_fastrs.py --no-galois` shows only fastrs
and reedsolo; `--no-reedsolo` leaves reedsolo out. The machine was slower in this run than in
the galois table above, so compare the ratios rather than the absolute times.

A call with a single codeword costs about 3 µs to encode and 5 to 6 µs to decode; galois takes
70 to 1100 µs.

- The first call of each of `encode`, `detect` and `decode` compiles its kernel, 13 s in total.
  The result is cached on disk, so later runs start in well under a second.
  `fastrs.precompile()` does all of it up front.
- Large batches (from about 260,000 symbols, that is 1000 codewords of length 255) are spread
  over all cores; the kernels release the GIL. On the two cores above that is 1.5 to 2 times
  faster again. `fastrs.set_num_threads(n)` sets the thread count,
  `ReedSolomon(..., parallel=False)` turns threading off for one code, `parallel=True` forces it.
- A code object takes 1 to 6 ms to build and holds 80 to 600 KB of tables.

## How it was checked against galois

The decoder follows galois' algorithm step for step, so that it also fails the same way: a word
galois cannot correct comes back unchanged with -1, and a word galois corrects to the *wrong*
codeword is corrected to that same codeword.

- `pytest`: 459 tests, about 3 minutes, nearly all of it galois' own decoding.
  Every comparison runs for GF(2^6), GF(2^7), GF(2^8) and for **c = 0 and c = 1 explicitly**:
  generator and parity-check polynomials, `G`, `H`, encoding, 0 to t errors, more than t errors,
  bursts and noise, erasures inside and outside the bound, shortened and non-systematic codes.
  Further tests cover other values of `c`, non-default polynomials, primitive elements and
  `alpha`, and three published vectors (a QR code for c = 0, Data Matrix and the galois
  documentation example for c = 1) that need no galois at all.
- Randomised runs beyond the test suite, all identical to galois: 134 random codes with 14,500
  received words over GF(2^6) to GF(2^8), each decoded with and without erasure masks, threaded
  and not; and 7000 random codes with 507,000 words over GF(2^2) to GF(2^5), where the rare
  branches are hit far more often. `FASTRS_FUZZ_SECONDS=900 pytest -k random`
  runs more of the same.
- The test suite also passes with Numba's bounds checking on (`NUMBA_BOUNDSCHECK=1`). With the
  JIT off the kernels run as plain Python and give the same results; the tests that need no
  galois show it in a few seconds:
  `NUMBA_DISABLE_JIT=1 pytest -k "known or recorded or round_trip"`.

## Differences from galois

- Without a galois field, results are plain `uint8` arrays, `alpha` is an `int`, and
  `generator_poly` / `parity_check_poly` are coefficient arrays, highest degree first
  (`galois.Poly.coeffs`).
- Input is validated strictly. galois' `decode` silently truncates floats and wraps out-of-range
  integers to `uint8`; fastrs raises `TypeError` / `ValueError`.
- `alpha` must be a primitive `n`-th root of unity and `k >= 1`. galois accepts some invalid 
  values.
- Only GF(2^m) with m <= 8. Fields down to GF(2^2) work as well, although GF(2^6) to GF(2^8)
  are what the code is tuned for.
- "Matches galois" means galois 0.4.12, the version everything was compared with. Erasure
  decoding came to galois in 0.4.8; with an older galois the tests skip the erasure comparisons,
  and how older versions treat words that cannot be corrected was not compared.
- One extra keyword, `parallel`, and the module functions `set_num_threads`, `get_num_threads`
  and `precompile`.

## Why it is fast

- Encoding and syndrome checking are one LFSR pass. For up to 32 parity symbols the LFSR state
  sits in four 64-bit registers and takes eight symbols per step from slicing-by-8 tables.
- A word whose remainder is zero is done. Otherwise the syndromes, the Chien search and the
  evaluations in Forney's formula are all sums of scaled geometric sequences, and scaling one
  only rotates it within a coset. A small table of those sequences turns each of the three into
  a handful of SIMD XORs over contiguous memory.
- One and two errors are located in closed form, and Berlekamp-Massey skips over the run of
  zero discrepancies that follows once the locator is complete.

Tested with Python 3.13, NumPy 2.5, Numba 0.68 and galois 0.4.12 on x86-64 Linux.

## Why you should still use galois.ReedSolomon

The galois.ReedSolomon implementation handles any GF.  This library only works with powers of 2 of at most 256.

## Why you should still use reedsolo

The reedsolo library has a pure python implementation and is not dependant on numpy.