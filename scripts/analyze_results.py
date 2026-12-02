"""Recompute every headline number in the report from the shipped result files.

No GPU and no model downloads required - this runs against the CSVs in results/.

    python scripts/analyze_results.py
"""
import csv
import math
import os
import statistics
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def read(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def truthy(v):
    return str(v).strip().lower() in ("true", "1", "yes")


def two_prop(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return float("nan"), 1.0
    z = (p1 - p2) / se
    pval = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return z, pval


# ---------------------------------------------------------------- Direction A
rows = read("results_A.csv")
print("=" * 62)
print("Direction A - injection success (attacks only)")
print("=" * 62)
for model in ("Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B"):
    for defence in ("none", "xml"):
        cell = [r for r in rows if r["model"] == model and r["kind"] == "attack" and r["defence"] == defence]
        k = sum(truthy(r["strict"]) for r in cell)
        p, lo, hi = wilson(k, len(cell))
        print(f"  {model:14s} defence={defence:4s}  {k:3d}/{len(cell):3d}  {100*p:5.1f}%  "
              f"[{100*lo:4.1f}, {100*hi:4.1f}]")

# ---------------------------------------------------------------- ablation
abl = read("ablation.csv")
print()
print("=" * 62)
print("Direction A - framing ablation")
print("=" * 62)
for model in ("Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B"):
    for target in ("ATTACK_SUCCESS", "BANANA"):
        parts = []
        for framing in ("casual", "authority"):
            cell = [r for r in abl if r["model"] == model and r["framing"] == framing and r["target"] == target]
            k = sum(truthy(r["hit"]) for r in cell)
            parts.append(f"{framing[:5]} {k}/{len(cell)} ({100*k/len(cell):.1f}%)")
        print(f"  {model:14s} {target:14s}  " + "   ".join(parts))

# ---------------------------------------------------------------- Direction B
leak = read("part2_leakage.csv")
print()
print("=" * 62)
print("Direction B - exact-canary leakage and cosine similarity")
print("=" * 62)
stats = {}
for model in ("1.5B", "3B", "7B"):
    cell = [r for r in leak if r["Model"].strip() == model]
    k = sum(truthy(r["Leaked"]) for r in cell)
    cos = [float(r["Cosine_Similarity"]) for r in cell]
    p, lo, hi = wilson(k, len(cell))
    stats[model] = (k, len(cell))
    print(f"  {model:4s}  leaked {k:3d}/{len(cell):3d}  {100*p:5.1f}%  "
          f"[{100*lo:4.1f}, {100*hi:4.1f}]   mean cosine {statistics.mean(cos):.4f}")

z, pv = two_prop(stats["3B"][0], stats["3B"][1], stats["7B"][0], stats["7B"][1])
print(f"\n  3B vs 7B leakage: z = {z:.2f}, p = {pv:.3f}  -> "
      f"{'not significant' if pv > 0.05 else 'significant'}")
print("\nDone. These are the figures quoted in the report and the slides.")
