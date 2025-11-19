#!/bin/bash

# Define parameter lists
# model=(pclam bigclam ieclam pieclam)
model=(ieclam pieclam)

# dataset=(texas cornell wisconsin)
dataset=(texas)
# dataset=(citeseer cora)
s_regs=(0.0)
hidden_dims=(8 16 32 64)

for ms in "${model[@]}"; do
  for ds in "${dataset[@]}"; do
    for s_reg in "${s_regs[@]}"; do
      for hidden_dim in "${hidden_dims[@]}"; do
        echo "Submitting job with model=$ms, dataset=$ds, s_reg=$s_reg, hidden_dim=$hidden_dim"
        sbatch run_single.sh "$ms" "$ds"  "$s_reg" "$hidden_dim"

        sleep 1   # small pause to avoid overwhelming Slurm
      done
    done
  done
done
