"""Labels from one reading of the 60 sampled tests (scan/audit_sample.json), and the weighted estimate."""
import json, math, csv
L = dict(outside=[10, 24, 41, 43, 44, 45, 47, 48, 49, 50, 53, 55, 56, 58],
         test_file=[7, 9, 14, 20, 32, 38, 46, 54, 59],
         own_output=[31, 34, 57],
         not_a_result=[1, 8, 11, 29])
lab = {i: k for k, v in L.items() for i in v}
S = json.load(open("scan/audit_sample.json")); T = json.load(open("scan/summary.json"))
w1 = T["tests_status"]["sourced"] / T["tests"]; w0 = 1 - w1
with open("scan/audit_sample.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["n", "package", "file", "test", "scanner_says", "reading_says"])
    for i, s in enumerate(S): w.writerow([i, s[0], s[1], s[2], "source nearby" if s[3] == "sourced" else "no source nearby", lab.get(i, "unstated")])
for k in list(L) + ["unstated"]:
    a = sum(lab.get(i, "unstated") == k for i in range(40)); b = sum(lab.get(i, "unstated") == k for i in range(40, 60))
    p = w0 * a / 40 + w1 * b / 20
    se = math.sqrt(w0**2 * (a/40)*(1-a/40)/40 + w1**2 * (b/20)*(1-b/20)/20)
    print(f"{k:13} {a:2}/40 {b:2}/20  weighted {100*p:4.1f}%  (95% about {100*max(0,p-1.96*se):.0f}-{100*(p+1.96*se):.0f}%)")
