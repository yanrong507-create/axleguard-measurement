# -*- coding: utf-8 -*-
"""Derived tables that match the definitions used in the report.

Two conventions differ between the raw experiment files and the paper:

1. "Load"  ->  paper: false alarms / good parts (negative class).
              raw files (operating_points.csv, capacity_points.csv): fp / all images.
2. Cost ratio sweep -> paper: cost recomputed at each miss:review ratio
              (miss = ratio * 50).  raw ratio2.csv / ratio_sensitivity.csv keep the
              20:1 constants in the test_cost column.

This script writes the corrected versions so that the published numbers can be
checked against the archive.
"""
import pandas as pd

OUT = "/tmp/ind/"
C_REVIEW = 50.0          # CNY per manual re-inspection
TEST_NEG = 3978          # good images in the 7,910-image test set

# --- 1. operating points, load over the negative class -----------------------
op = pd.read_csv(OUT + "operating_points.csv")
op["load_pct_over_good"] = (op.test_fp / TEST_NEG * 100).round(1)
op[["op", "thr", "test_fn", "test_fp", "test_recall", "test_cost",
    "cost_lo", "cost_hi", "load_pct_over_good"]].to_csv(
    OUT + "operating_points_recalc.csv", index=False)

cap = pd.read_csv(OUT + "capacity_points.csv")
cap["test_load_pct_over_good"] = (cap.test_fp / TEST_NEG * 100).round(1)
cap[["budget_pct", "budget_fp", "thr", "val_fp", "test_fp", "test_fn",
     "test_recall", "test_cost", "hours", "test_load_pct_over_good"]].to_csv(
    OUT + "capacity_points_recalc.csv", index=False)

# --- 2. ratio sweep, cost recomputed at each ratio ---------------------------
r2 = pd.read_csv(OUT + "ratio2.csv")
r2["miss_cost"] = r2.ratio * C_REVIEW
r2["test_cost_at_ratio"] = (r2.test_fn * r2.miss_cost + r2.test_fp * C_REVIEW).round(0)
r2[["ratio", "thr", "val_fp", "val_fn", "test_fp", "test_fn", "test_recall",
    "test_cost_at_ratio"]].to_csv(OUT + "ratio_costs_recalc.csv", index=False)

print(op[["op", "test_fp", "load_pct_over_good"]].to_string(index=False))
print(r2[["ratio", "thr", "test_fp", "test_fn", "test_cost_at_ratio"]].to_string(index=False))
print(cap[["budget_pct", "test_fp", "test_load_pct_over_good"]].to_string(index=False))
