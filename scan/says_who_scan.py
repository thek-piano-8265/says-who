"""says_who_scan: list the expected numbers in a Python test suite and ask each one "says who?"

An *expected number* is a literal with at least MIN_DIGITS significant digits that sits on
the expected side of an assertion (assert ==, approx/isclose, assert_allclose,
assert_almost_equal, assertAlmostEqual ...). Small round numbers (0, 1, 0.5, 100) are
skipped: anyone can check those in their head.

A number counts as SOURCED when a hint of an outside source is written in the test
function that holds it, in the comment block right above that function, or in the
docstring of its class. The hint list is deliberately generous (a URL, a DOI, a year in
brackets, "table", "textbook", "computed with", a named package ...), so the sourced
share is an upper bound. FILE means the only hint is elsewhere in the same file.

Usage:  python says_who_scan.py PATH [PATH ...] --out ledger.csv
PATH may be a folder, a .tar.gz or a .zip.  Only reads text; never imports or runs it.
"""
import argparse, ast, csv, os, re, sys, tarfile, zipfile

MIN_DIGITS = 4
CMP_CALLS = {"assert_allclose", "assert_almost_equal", "assert_approx_equal", "assert_array_almost_equal",
             "assert_array_equal", "assert_equal", "assertAlmostEqual", "assertEqual", "assertAlmostEquals",
             "assert_close", "assert_quantity_allclose", "isclose", "allclose", "approx", "assertArrayAlmostEqual",
             "assert_nan_equal", "assert_array_almost_equal_nulp", "assertAllClose"}
TOL_KW = {"rtol", "atol", "rel", "abs", "decimal", "places", "delta", "rel_tol", "abs_tol", "tol", "significant",
          "err_msg", "msg", "verbose", "equal_nan"}
HINT = re.compile(r"""https?://|\bdoi\b|10\.\d{4,}/|\bet\s+al\b|\b(19|20)\d\d[a-z]?\s*\)|\(\s*(19|20)\d\d|
  \btable\b|\bfig(ure)?\b|\beq(uation|n)?s?\b\.?\s*\(?\d|\btextbook\b|\bhandbook\b|\bbook\b|\bpaper\b|\barticle\b|\bpage\b|\bpp?\.\s*\d|
  \breferences?\b|\bref\b|\baccording\s+to\b|\btaken\s+from\b|\bvalues?\s+from\b|\bdata\s+from\b|\bresults?\s+from\b|\bobtained\s+(from|with|using|by)\b|
  \b(computed|calculated|generated|checked|verified|validated|compared|tested)\s+(with|using|by|in|from|against|via)\b|
  \bcompar(e|ison)\s+(to|with|against)\b|\bagainst\b|\bNIST\b|\bNOAA\b|\bNASA\b|\bJPL\b|\bUSNO\b|\bIAU\b|\bISO\b|\bSTRD\b|\bHORIZONS\b|
  \bmatlab\b|\bmathematica\b|\bwolfram\b|\bstata\b|\bSAS\b|\bSPSS\b|\bJASP\b|\bjamovi\b|\bexcel\b|\bfortran\b|\boctave\b|\bjulia\b|\bmaple\b|\bmpmath\b|\bsympy\b|
  \bin\s+R\b|\bR\s+(package|code|version|script|function)\b|\blibrary\(|\bfrom\s+R\b|\busing\s+R\b|\bCRAN\b|
  \bby\s+hand\b|\bhand[-\s]?(calculated|computed)\b|\banalytic(al|ally)?\b|\bexact\b|\bclosed[-\s]form\b|\bderived\b|\bpublished\b|\bliterature\b|
  \bcertified\b|\bexample\s+(from|in|\d)|\bcoolprop\b|\brefprop\b|\bscipy\b.*\bsays\b|\bground\s+truth\b""", re.I | re.X)


def py_files(path):
    if os.path.isdir(path):
        for d, _, fs in os.walk(path):
            for f in fs:
                if f.endswith(".py"):
                    p = os.path.join(d, f)
                    yield os.path.relpath(p, path).replace("\\", "/"), open(p, "rb").read()
    elif path.endswith(".zip"):
        z = zipfile.ZipFile(path)
        for n in z.namelist():
            if n.endswith(".py"):
                yield n, z.read(n)
    else:
        with tarfile.open(path) as t:
            for m in t:
                if m.isfile() and m.name.endswith(".py"):
                    yield m.name, t.extractfile(m).read()


def is_test(n):
    b = os.path.basename(n)
    return b.startswith("test") or b.endswith("_test.py")


def digits(text):
    t = re.sub(r"[eE][+-]?\d+$", "", text.replace("_", "")).replace(".", "").lstrip("0")
    return len(t.rstrip("0") if "." not in text else t)


def segment(n, blines):
    """Source text of a one-line literal (byte offsets, so non-ASCII lines are safe)."""
    return blines[n.lineno - 1][n.col_offset:n.end_col_offset].decode("utf-8", "replace")


def literals(node, blines):
    """Float literals (>= MIN_DIGITS significant digits) under node, tolerance keywords left out."""
    out, stack = [], [node]
    while stack:
        n = stack.pop()
        if isinstance(n, ast.keyword) and n.arg in TOL_KW:
            continue
        if isinstance(n, ast.Constant) and isinstance(n.value, float):
            seg = segment(n, blines)
            if digits(seg) >= MIN_DIGITS:
                out.append((n.lineno, seg))
        stack.extend(ast.iter_child_nodes(n))
    return out


def callname(n):
    f = n.func
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")


def expected_nodes(fn):
    """Yield (assert line, node) for the sides of assertions that hold plain data, not calls under test."""
    names = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            names.setdefault(n.targets[0].id, []).append(n.value)

    def data(n):
        """literal containers, unary minus, np.array([...]), number * unit, or a name bound to one of those"""
        if isinstance(n, ast.Constant):
            return True
        if isinstance(n, ast.UnaryOp):
            return data(n.operand)
        if isinstance(n, (ast.List, ast.Tuple)):
            return bool(n.elts) and all(data(e) for e in n.elts)
        if isinstance(n, ast.BinOp):
            return (data(n.left) or data(n.right)) and not any(isinstance(x, ast.Call) for x in ast.walk(n))
        if isinstance(n, ast.Call):
            return callname(n) in {"array", "asarray", "approx", "Quantity", "Series", "float", "float64"} and bool(n.args) and data(n.args[0])
        return False

    def resolve(n):
        if isinstance(n, ast.Name) and len(names.get(n.id, [])) == 1 and data(names[n.id][0]):
            return names[n.id][0]
        return n if data(n) else None

    for n in ast.walk(fn):
        sides = []
        if isinstance(n, ast.Assert):
            for c in ast.walk(n.test):
                if isinstance(c, ast.Compare):
                    sides += [c.left, *c.comparators]
                elif isinstance(c, ast.Call) and callname(c) in CMP_CALLS:
                    sides += c.args[:2]
        elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and callname(n.value) in CMP_CALLS:
            sides = n.value.args[:2]
        for s in sides:
            r = resolve(s)
            if r is not None:
                yield n.lineno, r


def scan_source(name, raw):
    try:
        src = raw.decode("utf-8", "replace")
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return
    lines = src.splitlines()
    blines = src.encode("utf-8").splitlines()
    comments_docs = "\n".join(l[l.index("#"):] for l in lines if "#" in l) + "\n" + "\n".join(
        ast.get_docstring(x) or "" for x in ast.walk(tree)
        if isinstance(x, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)))
    file_hint = bool(HINT.search(comments_docs))
    parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn.name.lower().startswith("test"):
            continue
        top = min([fn.lineno] + [d.lineno for d in fn.decorator_list]) - 1
        a = top
        while a > 0 and lines[a - 1].lstrip().startswith("#"):
            a -= 1
        body = lines[a:fn.end_lineno]
        text = "\n".join(l[l.index("#"):] for l in body if "#" in l) + "\n" + (ast.get_docstring(fn) or "")
        text += "\n" + "\n".join(n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 25)
        p = parents.get(fn)
        if isinstance(p, ast.ClassDef):
            text += "\n" + (ast.get_docstring(p) or "")
        m = HINT.search(text)
        seen = set()
        for al, node in expected_nodes(fn):
            for ln, seg in literals(node, blines):
                if (ln, seg) in seen:
                    continue
                seen.add((ln, seg))
                yield dict(file=name, test=fn.name, line=ln, number=seg,
                           status="sourced" if m else ("file" if file_hint else "none"),
                           hint=re.sub(r"\s+", " ", m.group(0))[:40] if m else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="ledger.csv")
    a = ap.parse_args()
    rows = []
    for p in a.paths:
        pk = re.sub(r"\.(tar\.gz|zip)$", "", os.path.basename(os.path.normpath(p)))
        mine = [dict(package=pk, **r) for n, raw in py_files(p) if is_test(n) for r in scan_source(n, raw)]
        tests = {(r["file"], r["test"]) for r in mine}
        src = {(r["file"], r["test"]) for r in mine if r["status"] == "sourced"}
        k = sum(r["status"] == "sourced" for r in mine)
        print(f"{pk:32} numbers {len(mine):6}  sourced {k:6} ({100*k/max(1,len(mine)):5.1f}%)   tests {len(tests):5}  with source {len(src):5} ({100*len(src)/max(1,len(tests)):5.1f}%)")
        rows += mine
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["package", "file", "test", "line", "number", "status", "hint"])
        w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
