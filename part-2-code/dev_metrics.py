# A) Compute dev metrics for T5 fine-tuned model

import os
from utils import compute_metrics

# ---- Paths (edit if your experiment_name is different) ----
gt_sql_path      = "data/dev.sql"
gt_record_path   = "records/ground_truth_dev.pkl"

model_sql_path   = "results/t5_ft_ft_experiment_dev.sql"
model_record_path= "records/t5_ft_ft_experiment_dev.pkl"

# ---- Compute metrics ----
sql_em, record_em, record_f1, model_error_msgs = compute_metrics(
    gt_sql_path,
    model_sql_path,
    gt_record_path,
    model_record_path
)

print("=== DEV METRICS FOR T5 FINE-TUNED MODEL ===")
print(f"Query EM   : {sql_em * 100:.2f}")
print(f"Record EM  : {record_em * 100:.2f}")
print(f"Record F1  : {record_f1 * 100:.2f}")
print(f"Num dev examples: {len(model_error_msgs)}")
