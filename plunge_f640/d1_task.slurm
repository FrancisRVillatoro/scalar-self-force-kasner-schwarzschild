#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
# One task of the full-history campaign:  d1_task.slurm NAME LO HI H
# (cpus, memory, time and log file are set by submit_d1.sh from d1_tasks.txt)
BASE=$FSCRATCH/self_force_f640
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
type module > /dev/null 2>&1 || source /etc/profile > /dev/null 2>&1
module purge
module load python/3.11.4
python3 -u $BASE/code/d1_block.py --name $1 --lo $2 --hi $3 --h $4 --out $BASE/out --raw $BASE/raw --build $BASE/build
