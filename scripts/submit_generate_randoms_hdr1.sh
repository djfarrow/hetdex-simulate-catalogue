#~/bin/bash

#
# Generate a random catalogue, that optionally
# has P(LAE) in it
#

#$ -N randoms_hdr1_oii
#$ -S /bin/bash
#$ -P hetdex
#$ -l h_rt=2:00:00 
#$ -cwd
#$ -t 1-1442:20
#$ -l h_vmem=12g

# load modules and Python 
module purge
module load intel
module load jdk
. /afs/ipp/.cs/anaconda/amd64_generic/3/5.3.0/etc/profile.d/conda.sh
conda activate /data/hetdex/u/dfarrow/conda-envs/py3

#Hack to run off cluster
#SGE_TASK_ID=1
#SGE_TASK_STEPSIZE=2

# Config
SEED_BASE=123 # For LAEs
SEED_BASE=456 # For OIIS
datadir=/data/hetdex/u/dfarrow/hetdex_data/hdr1/flims/
list=/data/hetdex/u/dfarrow/hetdex_data/hdr1/flims/list

line=oii
outputbase=/data/hetdex/u/dfarrow/hetdex_data/hdr1/randoms_${line}
config_file=/data/hetdex/u/dfarrow/hetdex_data/hdr1/randoms_${line}/${line}_universe.cfg

# Compute range of realisations to run
startv=`expr ${SGE_TASK_ID}`
endv=`expr ${SGE_TASK_ID} + ${SGE_TASK_STEPSIZE} - 1`

for i in $(seq ${startv} ${endv})
do
   seed=`expr ${SEED_BASE} + ${i}`
   file=`head -n ${i} ${list} | tail -n 1`
   datevshot=`echo $file | awk 'BEGIN {FS="_"}{print $1}'`
   out="${outputbase}/${datevshot}.fits"

   echo "Running "$file
   hetdex_mock_catalogue --mode sencubes $config_file $datadir/$file $out 

done

