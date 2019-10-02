#~/bin/bash

#
# Generate a random catalogue, that optionally
# has P(LAE) in it
#
#  22 minutes per run with 7GB of vmen

#$ -N randoms_spring_oii
#$ -S /bin/bash
#$ -P hetdex
#$ -l h_rt=2:00:00 
#$ -cwd
#$ -t 1-10:1
#$ -l h_vmem=12g

# load modules and Python 
module purge
module load intel
module load jdk
. /afs/ipp/.cs/anaconda/amd64_generic/3/5.3.0/etc/profile.d/conda.sh
conda activate /data/hetdex/u/dfarrow/conda-envs/py3

#Hack to run off cluster
#SGE_TASK_ID=$1
#SGE_TASK_STEPSIZE=3

# Config
line=oii
SEED_BASE=123 # For OIIs
#SEED_BASE=456 # For LAES
mask=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/mask_v9/mask_full_fplane_psbu.ply
outputbase=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/log_normal_new_version_v6

# This shouldn't need to change
MANGLE="/afs/ipp-garching.mpg.de/home/d/dfarrow/mangle2.2/bin"
TMPDIR=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/temp/task_random_${SGE_TASK_ID}_${line}/
#TMPDIR=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/temp/task_${SGE_TASK_ID}_${line}/
outputcatdir=$outputbase/randoms
config_fn=$outputbase/common_configuration_stuff/${line}_universe.cfg
mkdir -p $outputcatdir
mkdir -p $TMPDIR
cd $TMPDIR

# These values set for the V5 LFs to give same number as real sources
if [ "$line" = "lae" ]; then
    NRANDS=17000000
elif [ "$line" = "oii" ]; then
    NRANDS=4000000
else
   echo "Line not recognized!"
   exit 1
fi

# Compute range of realisations to run
startv=`expr ${SGE_TASK_ID}`
endv=`expr ${SGE_TASK_ID} + ${SGE_TASK_STEPSIZE} - 1`

startv=$1
endv=$2

for i in $(seq ${startv} ${endv})
do
   seed=`expr ${SEED_BASE} + ${i}`
   echo "Running "$i

   $MANGLE/ransack -c${seed} -r${NRANDS} $mask tmp_${i}.txt

   # Remove header
   awk 'NR>1' tmp_${i}.txt > tmp_${i}_nohead.txt

   # Convert to FITs
   stilts tpipe in=tmp_${i}_nohead.txt out=tmp_${i}_nohead.fits ifmt=ascii ofmt=fits

   # Create randoms! 
   hetdex_mock_catalogue --mode ransack --extended_output  ${config_fn} tmp_${i}_nohead.fits $outputcatdir/${line}_randoms_${i}.fits

done

#rm $TMPDIR


