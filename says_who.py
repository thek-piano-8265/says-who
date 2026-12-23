"""says_who: keep one short note of where each expected number in a test suite came from.

    python says_who.py draft TESTS            write or update TESTS/SAYS_WHO.csv
    python says_who.py check TESTS [--strict] report which numbers rest on a source outside the code

`draft` lists every expected number (see scan/says_who_scan.py), and expected values typed as a
formula, with an empty note and never
overwrites a note somebody already wrote. `check` reads the notes back. Test files are only
read as text; they are never changed and never run.

Kinds of source
    published       a table, figure or worked example in a paper, book or standard
    by_hand         worked out separately from the code; the note shows how
    other_software  an independent program, with its version
    certified       a certified or reference data set
    test_file       the number is written in the input file the test reads
    own_output      copied from this code's own output: fine for spotting change, silent about truth
    (empty)         nobody has said yet
"""
import argparse, ast, csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan"))
from says_who_scan import py_files, is_test, scan_source, callname, CMP_CALLS

OUTSIDE = ("published", "by_hand", "other_software", "certified", "test_file")
KINDS = OUTSIDE + ("own_output", "")
FIELDS = ["file", "test", "number", "kind", "source"]


def formulas(name, raw):
    """Expected values typed as a formula, such as approx(1 / np.sqrt(2)): numbers and np/math calls only."""
    try:
        tree = ast.parse(raw.decode("utf-8", "replace"))
    except (SyntaxError, ValueError):
        return
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name.lower().startswith("test"):
            for c in ast.walk(fn):
                if isinstance(c, ast.Call) and callname(c) in CMP_CALLS:
                    for a in c.args[:2]:
                        inner = list(ast.walk(a))
                        if (any(isinstance(x, (ast.BinOp, ast.Call)) for x in inner) and callname_ok(inner)
                                and any(isinstance(x, ast.Constant) for x in inner)
                                and all(x.id in ("np", "numpy", "math") for x in inner if isinstance(x, ast.Name))):
                            yield name, fn.name, ast.unparse(a)


def callname_ok(nodes):
    return all(callname(x) not in CMP_CALLS | {"array", "asarray"} for x in nodes if isinstance(x, ast.Call))


def numbers(folder):
    out = []
    for name, raw in py_files(folder):
        if is_test(name):
            for r in scan_source(name, raw):
                k = (r["file"], r["test"], r["number"])
                if k not in out:
                    out.append(k)
            out += [k for k in dict.fromkeys(formulas(name, raw)) if k not in out]
    return sorted(out)


def notes(folder):
    p = os.path.join(folder, "SAYS_WHO.csv")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8", newline="") as f:
        return {(r["file"], r["test"], r["number"]): (r["kind"].strip(), r["source"].strip()) for r in csv.DictReader(f)}


def draft(folder):
    old, now = notes(folder), numbers(folder)
    with open(os.path.join(folder, "SAYS_WHO.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for k in now + sorted(k for k in old if k not in now and any(old[k])):   # keep notes whose number moved
            w.writerow([*k, *old.get(k, ("", ""))])
    return len(now), sum(k not in old for k in now)


def check(folder):
    said, now, bad = notes(folder), numbers(folder), []
    count = dict.fromkeys(KINDS, 0)
    for k in now:
        kind, src = said.get(k, ("", ""))
        if kind not in KINDS:
            bad.append((k, f"unknown kind {kind!r}")); kind = ""
        elif kind in OUTSIDE and not src:
            bad.append((k, f"{kind} but no source written")); kind = ""
        count[kind] += 1
        if not kind and not any(b[0] == k for b in bad):
            bad.append((k, "says who?"))
    return now, count, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["draft", "check"])
    ap.add_argument("folder")
    ap.add_argument("--strict", action="store_true", help="exit 1 when a number has no source")
    a = ap.parse_args(argv)
    if a.command == "draft":
        n, new = draft(a.folder)
        print(f"{n} expected numbers listed, {new} new. Fill in kind and source in {os.path.join(a.folder, 'SAYS_WHO.csv')}")
        return 0
    now, count, bad = check(a.folder)
    out = sum(count[k] for k in OUTSIDE)
    print(f"{len(now)} expected numbers: {out} rest on a source outside the code, {count['own_output']} on the code's own output, {count['']} unsaid")
    seen = set()
    for k, why in bad:
        if k not in seen:
            seen.add(k); print(f"  {k[0]}::{k[1]}  {k[2]}  {why}")
    return 1 if a.strict and count[""] else 0


if __name__ == "__main__":
    sys.exit(main())
