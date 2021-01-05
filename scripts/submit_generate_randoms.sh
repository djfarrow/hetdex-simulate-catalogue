#~/bin/bash

#
# Generate a random catalogue, that optionally
# has P(LAE) in it
#
#  22 minutes per run with 7GB of vmen

#$ -N randoms_spring_lae
#$ -S /bin/bash
#$ -P hetdex
#$ -l h_rt=6:00:00 
#$ -cwd
#$ -t 1-12:1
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

# Config (always lower case!)
line=lae
field=spring
#mask=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/raw_masks_2020/polygons/regSHOT_Fall_all-raw_psbu.ply
mask=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/raw_masks_2020/polygons/regSHOT_Spring_ext-raw_psbu.ply
outputbase=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/log_normal_new_version_v7

if [ "$field" = "fall" ]; then
   echo "Fall field randoms!"
   if [ "$line" = "lae" ]; then
       echo "LAEs"
       NRANDS=10000000
       SEED_BASE=456
   elif [ "$line" = "oii" ]; then
       echo "OIIs"
       NRANDS=2500000
       SEED_BASE=123 
   else
      echo "Line not recognized!"
      exit 1
   fi
elif [ "$field" = "spring" ]; then
   echo "Spring field randoms!"
   if [ "$line" = "lae" ]; then
       echo "LAEs!"
       NRANDS=17000000
       SEED_BASE=956
   elif [ "$line" = "oii" ]; then
       echo "OIIs!"
       NRANDS=4000000
       SEED_BASE=623 
   else
      echo "Line not recognized!"
      exit 1
   fi
else
   echo "Field not recognized"
   exit
fi


# This shouldn't need to change
MANGLE="/afs/ipp-garching.mpg.de/home/d/dfarrow/mangle2.2/bin"
TMPDIR=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/temp/task_random_${SGE_TASK_ID}_${line}_${field}/
outputcatdir=$outputbase/randoms_${field}
config_fn=$outputbase/common_configuration_stuff/${line}_universe_${field}.cfg
mkdir -p $outputcatdir
mkdir -p $TMPDIR
cd $TMPDIR

# Compute range of realisations to run
startv=`expr ${SGE_TASK_ID}`
endv=`expr ${SGE_TASK_ID} + ${SGE_TASK_STEPSIZE} - 1`

#startv=$1
#endv=$2

for i in $(seq ${startv} ${endv})
do
   seed=`expr ${SEED_BASE} + ${i}`
   echo "Running "$i

   $MANGLE/ransack -c${seed} -r${NRANDS} $mask tmp_${i}.txt

   # Remove header
   awk 'NR>1' tmp_${i}.txt > tmp_${i}_nohead.txt

   # Convert to FITs
   stilts tpipe in=tmp_${i}_nohead.txt out=tmp_${i}_nohead.fits ifmt=ascii ofmt=fits

   # Add redshifts etc. Seeds only unique if you run less 67 runs 
   seed=`expr ${seed} + 100` 
   hetdex_mock_catalogue --seed ${seed} --mode ransack --extended_output  ${config_fn} tmp_${i}_nohead.fits $outputcatdir/${line}_randoms_${i}.fits

done

rm $TMPDIR
