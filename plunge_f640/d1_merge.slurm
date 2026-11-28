#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Merge of the task results and packing for download (submitted by submit_d1.sh, starts when all tasks have ended)
BASE=$FSCRATCH/self_force_f640
type module > /dev/null 2>&1 || source /etc/profile > /dev/null 2>&1
module purge
module load python/3.11.4
python3 -u $BASE/code/d1_merge.py $BASE
