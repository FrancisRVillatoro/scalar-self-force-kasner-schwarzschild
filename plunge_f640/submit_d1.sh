#!/bin/bash
# Run F640 of the article (multipoles 41 <= l <= 640 of the full history) on a Slurm cluster.
# Submits one job per line of d1_tasks.txt and the merge job, which starts when all of them have ended.
# Layout: $BASE/code holds the files of this folder together with plunge/plunge.py and plunge/modes.py of the
# repository; the tasks create build/, out/ and raw/, and the merge job writes down/d1_results.tar.gz.
# Preparation, from the root of the repository:
#   BASE=$FSCRATCH/self_force_f640 && mkdir -p $BASE/code $BASE/logs && cp plunge_f640/* plunge/plunge.py plunge/modes.py $BASE/code/
# Submission: bash $BASE/code/submit_d1.sh
# The resources in d1_tasks.txt and the module line of d1_task.slurm and d1_merge.slurm are those of the
# cluster used for the article (Picasso, SCBI, Universidad de Malaga); adapt them to other clusters.
BASE=$FSCRATCH/self_force_f640
deps=""
: > $BASE/logs/jobs.txt
while read -r name lo hi h cpus mem tlim; do
    case "$name" in ""|\#*) continue ;; esac
    jid=$(sbatch --job-name=d1_$name --constraint=cpu --cpus-per-task=$cpus --mem=$mem --time=$tlim \
          --output=$BASE/logs/$name.out $BASE/code/d1_task.slurm $name $lo $hi $h < /dev/null 2>&1 \
          | awk '/Submitted batch job/ {print $4}')
    if [ -n "$jid" ]; then
        echo "$name $jid" | tee -a $BASE/logs/jobs.txt
        deps="$deps:$jid"
    else
        echo "$name NOT SUBMITTED"
    fi
done < $BASE/code/d1_tasks.txt
jid=$(sbatch --job-name=d1_merge --constraint=cpu --cpus-per-task=1 --mem=4G --time=00:20:00 --dependency=afterany$deps \
      --output=$BASE/logs/merge.out $BASE/code/d1_merge.slurm < /dev/null 2>&1 | awk '/Submitted batch job/ {print $4}')
echo "merge ${jid:-NOT SUBMITTED}" | tee -a $BASE/logs/jobs.txt
