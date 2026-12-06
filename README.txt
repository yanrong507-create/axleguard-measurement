CDT501 individual final paper — measurement archive
Lu Yanrong / 3231143 — revision r-1201

Companion to "Threshold-Based Decision Support for Safety-Critical Axle Crack Inspection".
Everything here was produced on the group's model (LR, C = 0.001, 64 x 64 greyscale) and the
group's split protocol; no classifier, feature or hyper-parameter was changed.

1. WHICH FILES TO READ FOR THE NUMBERS IN THE REPORT
   operating_points_recalc.csv   -> Table 3 (six operating rows, incl. the group baseline)
   capacity_points_recalc.csv    -> Table 4 (budget rows 2% to 30%)
   ratio_costs_recalc.csv        -> §4.3 ratio sweep (2:1, 5:1, 7:1)
   boot.json                     -> the 95% intervals in Table 3 (1,000 bootstrap resamples, seed 11)
   boot_capacity.json            -> the same 95% interval for the 5% capacity rule (Table 3, R5)
   failure_stats.csv             -> §4.6 error strata (brightness / contrast per outcome)
   summary.json, anal2.json      -> headline scalars used in the text
   The files without "_recalc" are the earlier pass of the same sweep; where they differ from
   the report, the "_recalc" version is the one quoted.

2. ONE COLUMN NEEDS CARE: THE TWO DEFINITIONS OF "LOAD"
   test_load            (operating_points.csv, capacity_points.csv)
       false alarms as a share of ALL test images       -> 190 / 7,910 = 2.4% for the default cut
   load_pct_over_good   (operating_points_recalc.csv, capacity_points_recalc.csv)
       false alarms as a share of the GOOD test images   -> 190 / 3,978 = 4.8% for the default cut
   The report uses the second definition throughout (it is what an inspector queues), so quote
   4.8%, 7.5%, 61.7%, 100%, 4.4%, 6.2% — never the 2.4%-style figures.

3. SCRIPTS
   exp.py                pHash + LSH near-duplicate grouping, group-aware 60/20/20 split, LR and
                         LinearSVC training, score dumps (probs.npz)
   anal.py               402-point threshold sweep on validation, operating points, PR and error
                         figures, bootstrap intervals
   anal2.py              cost-ratio sweep, capacity-constrained rule, load and cost tables
   fail.py               error-stratum analysis (brightness, contrast by TP/FP/FN/TN)
   recalc.py             recomputes the load and cost columns on the good-part denominator and
                         writes the *_recalc.csv files quoted in the report
   fig_capacity_v2.py    redraws Figure 3 with the load axis on the good-part denominator
   test_split.py         sanity check of the split (group integrity, no image in two partitions)

   Environment: Python 3.9.6, numpy 2.0.2, scipy 1.13.1, scikit-learn 1.5.2,
   pillow 11.3.0, matplotlib 3.9.4, pandas 2.3.3. Run order: exp.py -> anal.py -> anal2.py ->
   fail.py -> recalc.py -> fig_capacity_v2.py. Seed 42 for the split, seed 11 for the bootstrap.

4. KNOWN, REPORTED DISCREPANCY WITH THE GROUP
   Split cardinality: 24,173 / 7,917 / 7,910 here against 24,111 / 7,922 / 7,967 in the group
   report; test AUC 0.9399 against 0.9345. The pre-split grouping structure matches in kind, not
   in exact counts: 6,134 non-singleton groups against the group's 6,104, 13,418 grouped images
   against 13,320, 26,582 singletons, 32,716 groups in total (the same total the group reports),
   and 108,034 candidate pairs. The two components differ slightly because this re-run merges a
   slightly different set of cross-class pairs, and the shuffle assignment also differs, because
   the group's seed and row order are not recorded.
   The report states this in §3.1 and quotes all group figures as baseline, never re-derived.
