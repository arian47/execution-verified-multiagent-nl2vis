#!/usr/bin/env python3
"""Stratified VisEval subset (single-table instances, first query of each).

Full VisEval data lives under third_party/viseval/ after setup.
--counts reprints data/viseval150 and does not write it.

Usage:
  select_subset.py --counts
  select_subset.py --out data/viseval150 --seed 20261017
"""
import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VISEVAL_SRC = REPO / "third_party/viseval"
FULL = VISEVAL_SRC / "data" / "visEval_dataset"
DEFAULT_OUT = REPO / "data/viseval150"
QUOTA = {"Bar": 50, "Pie": 25, "Line": 20, "Stacked Bar": 15, "Scatter": 15,
         "Grouping Scatter": 15, "Grouping Line": 10}


def id_key(k):
    return (int(k.split("@")[0]), k)


def report(chosen, single):
    one_table = all(k in single for k in chosen)
    print("n =", len(chosen), "| dbs =", len({v["db_id"] for v in chosen.values()}))
    print("one_table =", one_table)
    print("chart:", dict(Counter(v["chart"] for v in chosen.values())))
    print("hardness:", dict(Counter(v["hardness"] for v in chosen.values())))


def counts(folder: Path):
    chosen = json.loads((folder / "visEval.json").read_text(encoding="utf-8"))
    single = json.loads((FULL / "visEval_single.json").read_text(encoding="utf-8"))
    report(chosen, single)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--counts", action="store_true")
    a = ap.parse_args()
    if a.counts or not a.out:
        counts(DEFAULT_OUT)
        return
    single = json.loads((FULL / "visEval_single.json").read_text(encoding="utf-8"))
    rng = random.Random(a.seed)
    chosen = {}
    for chart, quota in QUOTA.items():
        pool = {k: v for k, v in single.items() if v["chart"] == chart}
        by_h = {}
        for k, v in pool.items():
            by_h.setdefault(v["hardness"], []).append(k)
        quota = min(quota, len(pool))
        exact = {h: quota * len(ks) / len(pool) for h, ks in by_h.items()}
        alloc = {h: int(x) for h, x in exact.items()}
        for h in sorted(exact, key=lambda h: exact[h] - alloc[h], reverse=True)[: quota - sum(alloc.values())]:
            alloc[h] += 1
        for h, ks in sorted(by_h.items()):
            for k in rng.sample(sorted(ks, key=id_key), alloc[h]):
                inst = dict(single[k])
                inst["nl_queries"] = inst["nl_queries"][:1]
                inst["query_meta"] = inst["query_meta"][:1]
                chosen[k] = inst
    out = Path(a.out)
    if not out.is_absolute():
        out = REPO / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "visEval.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    if not (out / "databases").exists():
        os.symlink(FULL / "databases", out / "databases")
    report(chosen, single)


if __name__ == "__main__":
    main()
