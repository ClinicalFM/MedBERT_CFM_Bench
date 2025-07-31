#!/bin/bash
#SBATCH --job-name=6_generate_shots
#SBATCH --output=logs/6_generate_shots_%A.out
#SBATCH --error=logs/6_generate_shots_%A.err
#SBATCH --time=2-00:00:00
#SBATCH --partition=normal
#SBATCH --mem=200G
#SBATCH --cpus-per-task=20

# Time to run: 2 mins

# Usage: sbatch 6_generate_shots.sh

BASE_EHRSHOT_DIR="../ASSETS"

labeling_functions=(

    "new_pancan"
)
path_to_database="${BASE_EHRSHOT_DIR}/femr/extract"
path_to_labels_dir="${BASE_EHRSHOT_DIR}/benchmark"
path_to_split_csv="${BASE_EHRSHOT_DIR}/../Data_Prep/formatted_data/split.csv"

shot_strats=("all")

for labeling_function in "${labeling_functions[@]}"; do
    for shot_strat in "${shot_strats[@]}"; do
    python3 6_generate_shots.py \
        --path_to_database $path_to_database \
        --path_to_labels_dir $path_to_labels_dir \
        --path_to_split_csv $path_to_split_csv \
        --labeling_function ${labeling_function} \
        --shot_strat ${shot_strat} \
        --n_replicates 5
    done
done

echo "Done!" >&2