# AxleGuard measurement archive (r-1201)

Companion to the CDT501 individual report *Threshold-Based Decision Support for Safety-Critical Axle Crack Inspection* (Lu Yanrong / 3231143).

Everything here was produced on the group model (logistic regression, C = 0.001, 64 x 64 greyscale) and the group split protocol; no classifier, feature or hyper-parameter was changed.

## File map

| File | Supports |
|---|---|
| operating_points_recalc.csv | Table 3 (six operating rows, incl. the group baseline) |
| capacity_points_recalc.csv | Table 4 (budget rows 2% to 30%) |
| ratio_costs_recalc.csv | Section 4.3 ratio sweep (2:1 to 10:1) |
| boot.json | 95% intervals in Table 3 (1,000 resamples, seed 11) |
| boot_capacity.json | 95% interval for the 5% capacity rule (Table 3, R5) |
| failure_stats.csv | Section 4.6 error strata |
| summary.json, anal2.json | headline scalars |

## Two definitions of load

`test_load` is false alarms over ALL test images; `load_pct_over_good` is false alarms over the GOOD test images. The report uses the second throughout (4.8%, 7.5%, 61.7%, 100%, 4.4%, 6.2%).

## Scripts and run order

exp.py -> anal.py -> anal2.py -> fail.py -> recalc.py -> fig_capacity_v2.py

Python 3.9.6, numpy 2.0.2, scipy 1.13.1, scikit-learn 1.5.2, pillow 11.3.0, matplotlib 3.9.4, pandas 2.3.3. Seed 42 for the split, seed 11 for the bootstrap.

## Known discrepancy with the group

Split cardinality 24,173 / 7,917 / 7,910 here against 24,111 / 7,922 / 7,967 in the group report; test AUC 0.9399 against 0.9345. Pre-split structure matches in kind: 6,134 non-singleton groups against 6,104, 13,418 grouped images against 13,320, 26,582 singletons, 32,716 groups in total, 108,034 candidate pairs.
