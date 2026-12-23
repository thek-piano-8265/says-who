"""Merge per-package ledgers, print the summary used in the proposal, draw the seeded audit sample."""
import csv, glob, random, statistics as st, json
rows = [r for f in sorted(glob.glob("parts/*.csv")) for r in csv.DictReader(open(f, encoding="utf-8"))]
by = {}
for r in rows: by.setdefault(r["package"], []).append(r)
keep = {p: v for p, v in by.items() if len(v) >= 20}          # rule fixed before looking at shares
rows = [r for v in keep.values() for r in v]
n = len(rows); s = {k: sum(r["status"] == k for r in rows) for k in ("sourced", "file", "none")}
tests = {}
for r in rows: tests.setdefault((r["package"], r["file"], r["test"]), r["status"])
ts = {k: sum(v == k for v in tests.values()) for k in s}
share = sorted((sum(r["status"] == "sourced" for r in v) / len(v), p, len(v)) for p, v in keep.items())
print("packages", len(keep), "numbers", n, {k: (v, round(100*v/n, 1)) for k, v in s.items()})
print("tests", len(tests), {k: (v, round(100*v/len(tests), 1)) for k, v in ts.items()})
print("median package share %.1f%%" % (100*st.median(x[0] for x in share)), "packages under 10%%: %d" % sum(x[0] < .10 for x in share), "over half:", [x for x in share if x[0] > .5])
json.dump(dict(packages=len(keep), numbers=n, numbers_status=s, tests=len(tests), tests_status=ts, share=share), open("summary.json", "w"), indent=1)
with open("ledger.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
random.seed(4379)
keys = sorted(tests); pick = random.sample([k for k in keys if tests[k] != "sourced"], 40) + random.sample([k for k in keys if tests[k] == "sourced"], 20)
json.dump([list(k) + [tests[k]] for k in pick], open("audit_sample.json", "w"), indent=0)
