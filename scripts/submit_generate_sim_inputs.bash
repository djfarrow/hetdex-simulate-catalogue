#~/bin/bash

#$ -N sim_inputs
#$ -S /bin/bash
#$ -P hetdex
#$ -q short
#$ -cwd
#$ -t 1212-2263:20
#$ -l h_vmem=6g

# load modules and Python 
module purge
. /afs/ipp/.cs/anaconda/amd64_generic/3/5.3.0/etc/profile.d/conda.sh
conda activate /data/hetdex/u/dfarrow/conda-envs/py3

outdir=run2
mkdir $outdir

# set seed
SEED_BASE=623

# Compute range of realisations to run
startv=`expr ${SGE_TASK_ID}`
endv=`expr ${SGE_TASK_ID} + ${SGE_TASK_STEPSIZE} - 1`

#startv=$1
#endv=$2

for i in $(seq ${startv} ${endv})
do
   seed=`expr ${SEED_BASE} + ${i}`
   echo "Running "$i

   datevshot=`head -q -n $i datevobs_all_2.1.txt | tail -n 1` 
   echo $datevshot
   hetdex_mock_catalogue --uniflux --seed ${seed} --mode sim-random-shot sim.cfg $datevshot $outdir 

done
