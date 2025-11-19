# B) Error analysis on dev set: categorize errors and dump examples.

import os
from collections import defaultdict

from load_data import load_lines
from utils import read_queries, load_queries_and_records

# -----------------------------
# Paths (edit if needed)
# -----------------------------
gt_sql = "data/dev.sql"
model_sql = "results/t5_ft_ft_experiment_dev.sql"
gt_rec = "records/ground_truth_dev.pkl"
model_rec = "records/t5_ft_ft_experiment_dev.pkl"
nl_dev = "data/dev.nl"

output_path = "dev_error_dump_t5.txt"

# -----------------------------
# Load data
# -----------------------------
nl_list = load_lines(nl_dev)
gt_sql_list = read_queries(gt_sql)
model_sql_list = read_queries(model_sql)

gt_qs, gt_records, _ = load_queries_and_records(gt_sql, gt_rec)
model_qs, model_records, model_errors = load_queries_and_records(model_sql, model_rec)

assert len(nl_list) == len(gt_sql_list) == len(model_sql_list) == len(gt_records) == len(model_records) == len(model_errors)
N = len(nl_list)
print(f"Loaded {N} dev examples.")

# -----------------------------
# Error classifier
# -----------------------------
def classify_error(i, gt_sql, pred_sql, gt_rec, pred_rec, err_msg):
    """
    Returns a string: one of
      - 'malformed_sql'
      - 'missing_join_or_table'
      - 'aggregation_or_superlative'
      - 'other'
    """

    # 1) Syntax / execution issues (bad SQL)
    if err_msg and "OperationalError" in err_msg:
        return "malformed_sql"

    # 2) Missing JOIN or wrong table: GT uses certain tables that model doesn’t mention
    #    (these tables hold names/cities and usually require joins).
    join_tables = ["airport", "airport_service", "city", "airline", "flight_stop", "date_day", "days"]
    for kw in join_tables:
        if kw in gt_sql.lower() and kw not in pred_sql.lower():
            return "missing_join_or_table"

    # 3) Aggregation / superlative mistakes: NL suggests "most", "least", "how many"
    #    but SQL lacks GROUP BY or proper aggregate.
    upper_gt = gt_sql.upper()
    upper_pred = pred_sql.upper()

    agg_keywords_nl = ["most", "least", "number of", "how many", "at least", "at most"]
    agg_keywords_sql = ["COUNT(", "MAX(", "MIN(", "SUM("]

    nl_text = nl_list[i].lower()
    # If NL suggests aggregation / superlative, but pred SQL lacks GROUP BY or aggregates.
    if any(kw in nl_text for kw in agg_keywords_nl):
        has_agg_gt = any(k in upper_gt for k in agg_keywords_sql) or "GROUP BY" in upper_gt
        has_agg_pred = any(k in upper_pred for k in agg_keywords_sql) or "GROUP BY" in upper_pred
        if has_agg_gt and not has_agg_pred:
            return "aggregation_or_superlative"

    # If query differs but records are identical, it’s a harmless variation – we skip it.
    if (gt_sql.strip() != pred_sql.strip()) and (set(gt_rec) == set(pred_rec)):
        return "other"

    # default bucket
    return "other"

# -----------------------------
# Categorize errors
# -----------------------------
error_buckets = defaultdict(list)

for i in range(N):
    gt = gt_sql_list[i]
    pred = model_sql_list[i]
    err_msg = model_errors[i]
    rec_gt = gt_records[i]
    rec_pred = model_records[i]

    # If exact match and no execution error, treat as correct and skip.
    if gt.strip() == pred.strip() and set(rec_gt) == set(rec_pred) and not err_msg:
        continue

    etype = classify_error(i, gt, pred, rec_gt, rec_pred, err_msg)
    error_buckets[etype].append(i)

# -----------------------------
# Print summary
# -----------------------------
print("\nError summary (COUNT/TOTAL over dev set)")
print(f"TOTAL = {N}")
for etype, idxs in error_buckets.items():
    print(f"{etype}: {len(idxs)}/{N}")

# -----------------------------
# Dump detailed examples
# -----------------------------
with open(output_path, "w") as f:
    f.write("Error summary (COUNT/TOTAL over dev set)\n")
    f.write(f"TOTAL = {N}\n\n")
    for etype, idxs in error_buckets.items():
        f.write(f"{etype}: {len(idxs)}/{N}\n")
    f.write("\n" + "="*80 + "\n\n")

    # For each error type, show up to 4 examples
    for etype, idxs in error_buckets.items():
        f.write("="*80 + "\n")
        f.write(f"Error Type: {etype} (COUNT={len(idxs)}, TOTAL={N})\n")
        f.write("="*80 + "\n\n")

        for idx in idxs[:4]:
            f.write("-"*80 + "\n")
            f.write(f"Example #{idx}\n")
            f.write(f"NL Question: {nl_list[idx]}\n\n")
            f.write(f"Ground Truth SQL:\n{gt_sql_list[idx]}\n\n")
            f.write(f"Model SQL:\n{model_sql_list[idx]}\n\n")
            f.write(f"SQL Error Message: {model_errors[idx]}\n\n")
            f.write(f"GT Records: {gt_records[idx]}\n")
            f.write(f"Model Records: {model_records[idx]}\n\n")

print(f"\nSaved error dump to: {output_path}")
