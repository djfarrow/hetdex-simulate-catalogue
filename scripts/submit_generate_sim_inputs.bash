#~/bin/bash

#$ -N sim_inputs
#$ -S /bin/bash
#$ -P hetdex
#$ -q short
#$ -cwd
#$ -t 2001-2201:10
#$ -l h_vmem=18g

# load modules and Python 
module purge
. /afs/ipp/.cs/anaconda/amd64_generic/3/5.3.0/etc/profile.d/conda.sh
conda activate /data/hetdex/u/dfarrow/conda-envs/py3

# set seed
SEED_BASE=523

# Compute range of realisations to run
startv=`expr ${SGE_TASK_ID}`
endv=`expr ${SGE_TASK_ID} + ${SGE_TASK_STEPSIZE} - 1`

#outdir=shots_${startv}_${endv}
outdir=shots_2001_2200_temp
#mkdir $outdir

startv=$1
endv=$2

for i in $(seq ${startv} ${endv})
do
   seed=`expr ${SEED_BASE} + ${i}`
   echo "Running "$i

   datevshot=`head -q -n $i all_datevshots.txt | tail -n 1` 
   echo $datevshot
   #hetdex_mock_catalogue --uniflux --seed ${seed} --mode sim-random-shot sim.cfg $datevshot $outdir 
   hetdex_mock_catalogue --seed ${seed} --mode sim-random-shot sim.cfg $datevshot $outdir 

done
