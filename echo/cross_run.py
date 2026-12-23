"""Run every author's tests against every author's code (same request, separate sessions).

A row of "green" on the diagonal only shows that an author agrees with itself.
"""
import json, os, re, subprocess, sys, tempfile, itertools, concurrent.futures as cf
HERE = os.path.dirname(os.path.abspath(__file__))
A = [json.load(open(os.path.join(HERE, f"author_{k}.json"), encoding="utf-8")) for k in range(1, 5)]

def one(job):
    fn, t, c = job
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        body = "import numpy as np\nimport pytest\nimport math\n" + A[c][fn]["code"] + "\n\n" + A[t][fn]["tests"] + "\n"
        open(os.path.join(d, "test_x.py"), "w", encoding="utf-8").write(body)
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider", "--tb=line", "test_x.py"],
                           cwd=d, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        last = [l for l in p.stdout.splitlines() if l.strip()][-1:] or [""]
        return fn, t + 1, c + 1, p.returncode == 0, last[0]

if __name__ == "__main__":
    jobs = list(itertools.product(A[0], range(4), range(4)))
    res = list(cf.ThreadPoolExecutor(8).map(one, jobs))
    json.dump(res, open(os.path.join(HERE, "cross_run.json"), "w"), indent=0)
    for fn in A[0]:
        own = sum(r[3] for r in res if r[0] == fn and r[1] == r[2]); oth = sum(r[3] for r in res if r[0] == fn and r[1] != r[2])
        print(f"{fn:26} own tests green {own}/4   other authors' tests green {oth}/12", [f"T{r[1]}>C{r[2]}" for r in res if r[0]==fn and not r[3]])
