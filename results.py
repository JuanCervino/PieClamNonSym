import glob
import re
import statistics
import os
import matplotlib.pyplot as plt

# Regex patterns
auc_pattern = re.compile(r"key='auc':\s*([0-9.]+)")
model_pattern = re.compile(r"model_name='([^']+)'")
ds_pattern = re.compile(r"ds_name='([^']+)'")
run_pattern = re.compile(r"_(\d+)\.log$")  # captures the run number
n_iter_pattern = re.compile(r'"n_iter":\s*([0-9]+)')

s_reg_vals = re.compile(r"['\"]s_reg['\"]:\s*([0-9.]+)")
results = {}



threshold = 4614685
n_iter = None

for filename in glob.glob("*.log"):
    # Extract run number
    run_match = run_pattern.search(filename)
    run_number = int(run_match.group(1)) if run_match else None

    if run_number is None or run_number <= threshold:
        continue  # skip files that don't meet the condition

    values = []
    model_name, ds_name = None, None

    with open(filename, "r") as f:
        for line in f:
            # Collect auc values
            auc_match = auc_pattern.search(line)
            s_match = s_reg_vals.search(line)
            n_iter_match = n_iter_pattern.search(line)
            if s_match:
                s_reg = float(s_match.group(1))
            if n_iter_match:
                n_iter = int(n_iter_match.group(1))
            if auc_match:
                values.append(float(auc_match.group(1)))

            # Extract model_name and ds_name
            if "args=Namespace" in line:
                m_match = model_pattern.search(line)
                d_match = ds_pattern.search(line)
                if m_match:
                    model_name = m_match.group(1)
                if d_match:
                    ds_name = d_match.group(1)

    if values:
        mean_val = statistics.mean(values)
        std_val = statistics.stdev(values) if len(values) > 1 else 0.0
        # if ds_name in ['cora', 'citeseer', 'pubmed']:
        # if ds_name in ['wisconsin', 'texas', 'cornell']:
        if ds_name in ['wisconsin', 'texas', 'cornell', 'cora', 'citeseer', 'pubmed']:

            print(f"{filename} → run={run_number}, iters={n_iter}, model={model_name}, dataset={ds_name}, s_reg = {s_reg} mean={mean_val:.6f}, std={std_val:.6f} - ${100*mean_val:.2f} \pm {100*std_val:.2f}$")
            # Store in dictionary
            results[filename] = {
                "run": run_number,
                "model": model_name,
                "n_iter": n_iter,
                "dataset": ds_name,
                "s_reg": float(s_reg),
                "mean": float(mean_val),
                "std": float(std_val)
            }
    else:
        # print(f"{filename} → run={run_number}, model={model_name}, dataset={ds_name}, no auc values found")
        pass
datasets = sorted(set(v["dataset"] for v in results.values()))

for dataset in datasets:
    print(f"\nDataset: {dataset}")
    for model in ["ieclam", "pieclam", "pclam", "bigclam"]:
        subset = [(v["n_iter"], v["run"], v["s_reg"], v["mean"], v["std"]) for v in results.values() if v["dataset"] == dataset and v["model"] == model]
        if subset:
            subset = sorted(subset, key=lambda x: x[0])
            print(f"  Model: {model}")
            for n_iter, run, s_reg, mean, std in subset:
                print(f"iters {n_iter}  run number {run}: s_reg={s_reg}: mean={mean:.6f}, std={std:.6f}")
#         subset = [(v["s_reg"], v["mean"], v["std"]) for v in results.values() if v["dataset"] == dataset and v["model"] == model]
#         if subset:
#             subset = sorted(subset, key=lambda x: x[0])
#             s_reg, mean, std = zip(*subset)
#             plt.errorbar(s_reg, mean, yerr=std, fmt='-o', label=f"{model} ({dataset})")

#     plt.xlabel("s_reg")
#     plt.ylabel("Mean Accuracy")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()

# plt.savefig("model_performance_comparison.png")