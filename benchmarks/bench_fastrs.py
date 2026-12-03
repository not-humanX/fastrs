"""
Benchmark fastrs, and galois.ReedSolomon and reedsolo.RSCodec next to it if they are installed.

    python benchmarks/bench_fastrs.py                     # the default set of codes
    python benchmarks/bench_fastrs.py --words 50000       # larger batches
    python benchmarks/bench_fastrs.py --no-galois         # skip galois
    python benchmarks/bench_fastrs.py --no-reedsolo       # skip reedsolo
    python benchmarks/bench_fastrs.py --code 255,239      # one code: n,k (repeatable)

Times are microseconds per codeword, best of several runs, for whole batches on one thread; the
last column of each block repeats the fastrs measurement on all threads. galois and reedsolo
need about a millisecond or more for a word with errors, so they are timed on fewer words.

reedsolo (https://pypi.org/project/reedsolo/) only does GF(2^8) here (q = 256), so it is compared
on the codes with n = 255 and left out of the others. It handles one word per call, so it is
driven by a Python loop over the batch; its codec is built as RSCodec(n - k, nsize=n, fcr=1,
prim=0x11d, generator=2), which is the same code as fastrs.ReedSolomon(n, k) (both fastrs and
galois default to c = 1, reedsolo to fcr = 0, hence the explicit fcr). Its outputs
are checked against fastrs before timing, except for random words, where the two decoders are
free to fail or miscorrect differently. A word reedsolo cannot correct raises an exception,
which is caught inside the timed loop (a cheap part of that case's cost).
"""

import argparse
import importlib.metadata
import inspect
import time

import numpy as np

import fastrs

try:
    import galois
except ImportError:
    galois = None

try:
    import reedsolo
except ImportError:
    reedsolo = None


def best(fn, repeats):
    result = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        result = min(result, time.perf_counter() - start)
    return result


def corrupt(rng, codewords, q, n_errors, n_erasures=0):
    """n_errors wrong symbols per word, plus n_erasures flagged (and scrambled) ones."""
    words = codewords.copy()
    flags = np.zeros(words.shape, dtype=bool)
    n = words.shape[1]
    for i in range(words.shape[0]):
        pos = rng.choice(n, n_errors + n_erasures, replace=False)
        words[i, pos] ^= rng.integers(1, q, pos.size, dtype=np.uint8)
        flags[i, pos[:n_erasures]] = True
    return words, (flags if n_erasures else None)


def reedsolo_case(codec, kind, data, flags, count):
    """A closure running reedsolo over the first `count` words, and its results, in fastrs' shape."""
    rows = [bytes(r) for r in data[:count]]
    erase = None if flags is None else [np.flatnonzero(f).tolist() for f in flags[:count]]

    def run():
        if kind == "enc":
            return [codec.encode(r) for r in rows]
        if kind == "det":
            return [codec.check(r) for r in rows]
        out = []
        for i, r in enumerate(rows):
            try:
                out.append(codec.decode(r, erase_pos=None if erase is None else erase[i])[0])
            except reedsolo.ReedSolomonError:
                out.append(None)
        return out

    return run


def reedsolo_matches(kind, got, expected):
    """Compare reedsolo's results with fastrs' for the same words (None = could not correct)."""
    if kind == "enc":
        return all(bytes(g) == bytes(e) for g, e in zip(got, expected))
    if kind == "det":
        return all((not all(g)) == bool(e) for g, e in zip(got, expected))
    return all(g is not None and bytes(g) == bytes(e) for g, e in zip(got, expected))


def bench(n, k, words, use_galois, use_reedsolo, threads):
    rs = fastrs.ReedSolomon(n, k)
    q, t, nr = rs.field.order, rs.t, n - k
    rng = np.random.default_rng(1)
    msg = rng.integers(0, q, (words, k), dtype=np.uint8)
    rs.parallel = False
    codewords = rs.encode(msg)
    cases = [("encode", "enc", msg, None), ("detect", "det", codewords, None), ("decode, no errors", "dec", codewords, None)]
    for e in sorted({1, 2, t // 2, t}):
        w, _ = corrupt(rng, codewords, q, e)
        cases.append((f"decode, {e} error{'s' if e > 1 else ''}" + (" (= t)" if e == t else ""), "dec", w, None))
    w, flags = corrupt(rng, codewords, q, nr // 4, nr // 2)
    cases.append((f"decode, {nr // 2} erasures + {nr // 4} errors", "dec", w, flags))
    garbage = rng.integers(0, q, (words, n), dtype=np.uint8)
    cases.append(("decode, random words (failures)", "dec", garbage, None))

    g = None
    if use_galois:
        g = galois.ReedSolomon(n, k)
        has_erasures = "erasures" in inspect.signature(g.decode).parameters

    def call(code, kind, data, flags):
        if kind == "enc":
            return code.encode(data)
        if kind == "det":
            return code.detect(data)
        return code.decode(data) if flags is None else code.decode(data, erasures=flags)

    r = None
    if use_reedsolo and q == 256:
        r = reedsolo.RSCodec(nr, nsize=n, fcr=1, prim=0x11D, generator=2)

    print(f"\nRS({n},{k}) over {rs.field.name}: t = {t}   [microseconds per codeword, {words} words]")
    header = f"  {'':36s}{'fastrs':>10s}"
    if g is not None:
        header += f"{'galois':>12s}{'ratio':>9s}"
    if r is not None:
        header += f"{'reedsolo':>12s}{'ratio':>9s}"
    if threads > 1:
        header += f"{f'fastrs x{threads}':>13s}"
    print(header)
    for label, kind, data, flags in cases:
        rs.parallel = False
        call(rs, kind, data[:16], None if flags is None else flags[:16])  # compile
        fast = best(lambda: call(rs, kind, data, flags), 9) / words * 1e6
        line = f"  {label:36s}{fast:10.3f}"
        if g is not None:
            slow_case = kind == "dec" and not (data is codewords)
            count = min(words, 200 if slow_case else 2000)
            gd = g.field(data[:count])
            gf = None if flags is None else flags[:count]
            if gf is not None and not has_erasures:
                line += f"{'n/a':>12s}{'':>9s}"
            else:
                assert np.array_equal(np.asarray(call(g, kind, gd, gf)), np.asarray(call(rs, kind, data[:count], gf)))
                ref = best(lambda: call(g, kind, gd, gf), 3) / count * 1e6
                line += f"{ref:12.2f}{ref / fast:8.0f}x"
        if r is not None:
            slow_case = kind == "dec" and not (data is codewords)
            count = min(words, 200 if slow_case else 2000)
            run = reedsolo_case(r, kind, data, flags, count)
            if data is not garbage:
                expected = {"enc": codewords, "det": None, "dec": msg}[kind]
                expected = rs.detect(data[:count]) if kind == "det" else expected[:count]
                assert reedsolo_matches(kind, run(), expected), f"reedsolo and fastrs disagree: {label}"
            ref = best(run, 3) / count * 1e6
            line += f"{ref:12.2f}{ref / fast:8.0f}x"
        if threads > 1:
            rs.parallel = True
            multi = best(lambda: call(rs, kind, data, flags), 9) / words * 1e6
            line += f"{multi:13.3f}"
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--words", type=int, default=20000, help="codewords per batch (default 20000)")
    parser.add_argument("--code", action="append", help="n,k of a code to benchmark; may be repeated")
    parser.add_argument("--threads", type=int, default=None, help="threads for the last column (default: all)")
    parser.add_argument("--no-galois", action="store_true", help="do not time galois")
    parser.add_argument("--no-reedsolo", action="store_true", help="do not time reedsolo")
    args = parser.parse_args()

    codes = [(255, 223), (255, 239), (127, 111), (63, 47)]
    if args.code:
        codes = [tuple(int(x) for x in spec.split(",")) for spec in args.code]
    if args.threads is not None:
        fastrs.set_num_threads(args.threads)
    threads = fastrs.get_num_threads()
    use_galois = galois is not None and not args.no_galois
    use_reedsolo = reedsolo is not None and not args.no_reedsolo
    print(
        f"fastrs {fastrs.__version__}"
        + (f", galois {galois.__version__}" if use_galois else "")
        + (f", reedsolo {importlib.metadata.version('reedsolo')}" if use_reedsolo else "")
        + f", {threads} thread(s)"
    )
    start = time.perf_counter()
    fastrs.precompile()
    print(f"kernels ready after {time.perf_counter() - start:.1f} s (compiled once, then loaded from the cache)")
    for n, k in codes:
        bench(n, k, args.words, use_galois, use_reedsolo, threads)


if __name__ == "__main__":
    main()
