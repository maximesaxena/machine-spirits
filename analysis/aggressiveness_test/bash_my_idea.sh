#$ -S /bin/bash
#$ -j y
#$ -N llm_experiment_data_leakage

# Request a maximum runtime of 24 hours
#$ -l h_rt=02:00:00

#$ -l gpu=true,gpu_type=(a100_80|rtx8000)
#$ -l tmem=40G
#$ -l tscratch=50G
#$ -cwd

# ----------------------------------------------------
# Load software environment
# ----------------------------------------------------

source /share/apps/source_files/python/python-3.10.0.source
source /share/apps/source_files/cuda/cuda-11.8.source
source /SAN/fca/llm_behaviour/venvs/llm_behaviour/bin/activate

export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"

echo "--- Starting job on $(hostname) at $(date) ---"
nvidia-smi || echo "No GPU visible."


# -----------------------------------------------------
# Download hugging face models to scratch
# -----------------------------------------------------

SCRATCH=/scratch0/masaxena/$JOB_ID.$SGE_TASK_ID
mkdir -p $SCRATCH
export HF_HOME=$SCRATCH/hf_cache

function finish {
    rm -rf $SCRATCH
}
trap finish EXIT ERR INT TERM

# ----------------------------------------------------
# Run your Python script (identical to your original)
# ----------------------------------------------------

python3.10 predictions.py

echo "--- Job finished at $(date) ---"
