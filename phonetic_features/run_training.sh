#!/bin/bash

#==================================================
# SLURM-specific directives
#==================================================
#SBATCH --partition=blanca-clearlab2   # Your partition
#SBATCH --qos=blanca-clearlab2         # Your Quality of Service
#SBATCH --account=blanca-clearlab2     # Your account
#==================================================
# Resource requests
#==================================================
#SBATCH --job-name=AudioDeepfake       # A name for your job
#SBATCH --nodes=1                      # Request one node
#SBATCH --ntasks=1                     # Request one task (often 1)
#SBATCH --cpus-per-task=4              # Request 4 CPUs
#SBATCH --mem=16G                      # Request 16GB of memory
#SBATCH --gres=gpu:1                   # Request 1 GPU

#==================================================
# Output and Error files
#==================================================
#SBATCH --output=slurm/job_output.%j.out     # Standard output file
#SBATCH --error=slurm/job_output.%j.err      # Standard error file

echo "Starting job $SLURM_JOB_ID on host $HOSTNAME"

module purge
module load anaconda

conda activate my_env

python auto_train.py

echo "Job finished."