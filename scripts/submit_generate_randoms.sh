#~/bin/bash

#
# Generate a random catalogue, that optionally
# has P(LAE) in it
#

#$ -N randoms-fall
#$ -S /bin/bash
#$ -P hetdex
#$ -cwd
#$ -q hetdex
#$ -l h_rss=25g
#$ -l h_vmem=25g
#$ -t 1-4:1
###$ -t 1-1189:1
###$ -t 1-2332:1

# load modules and Python 
module purge
module load intel
module load jdk
. /afs/ipp/.cs/anaconda/amd64_generic/3/5.3.0/etc/profile.d/conda.sh
conda activate /data/hetdex/u/dfarrow/conda-envs/py3

export OMP_NUM_THREADS=1

#Hack to run off cluster
#export SGE_TASK_ID=1
#export SGE_TASK_STEPSIZE=1

# all caps
line=LAE
# Actually now this runs for a 
# variety of S/N cuts
sncut=6.0

# default is 20
mult=20 
#1000

field=fall
base=/data/hetdex/u/dfarrow/hetdex_data/catalogue_3.0.1
#base=/data/hetdex/u/dfarrow/hetdex_data/sept_2022_simscaling
list=$base/${field}_datevshot
flimmodel="v4"


#outputbase=$base/karl_sim_comparison/sn${sncut}
#outputbase=$base/randoms_no_compl_cuts/
outputbase=$base/randoms_${line}_${flimmodel}_${field}
outputbase_vmax=$base/vmax_${sncut}_${flimmodel}_${field}
codedir=/afs/ipp-garching.mpg.de/home/d/dfarrow/hetdex/code/simulate_catalogue/

# list of job numbers to repeat
REDOLIST=$outputbase/redo

# Config
if [ "$line" == "LAE" ] 
then
    # was 123
    # 124 for spring LAEs
    # 573 for fall LAEs
    SEED_BASE=573 # For LAEs
    config_file=${outputbase}/universe_lae_${sncut}_${field}.cfg
    echo $config_file
elif [ "$line" == "OII" ] 
then
    SEED_BASE=456 # For OIIS
    config_file=${outputbase}/universe_oii_${sncut}_${field}.cfg
else
    echo "Unrecognized line option"
    exit
fi


cd $base

if [ $SGE_TASK_ID == 1 ]
then
    mkdir $outputbase
    mkdir $outputbase_vmax
fi


# Compute range of realisations to run
#startv=`expr ${SGE_TASK_ID}`
startv=`head -n ${SGE_TASK_ID} ${REDOLIST} | tail -n 1`
endv=`expr ${startv} + ${SGE_TASK_STEPSIZE} - 1`

echo "CONFIG ", $config_file

for i in $(seq ${startv} ${endv})
do
   seed=`expr ${SEED_BASE} + ${i}`

   echo ${list}
   datevshot=`head -n ${i} ${list} | tail -n 1`
   echo $datevshot

   out="${outputbase}/${datevshot}.fits"
   out_vmax="${outputbase_vmax}/"

   echo $out
   if [ -f $out ]; then
       echo "Output already found!"
       continue
   fi

   echo "Running "$file
   pwd
   hetdex_mock_catalogue --seed $seed --flim-model $flimmodel --mult $mult \
                         --input-mode on-the-fly --compl-model on-the-fly \
                         -- $config_file $datevshot  $out

   #python $codedir/scripts/compute_effective_volume.py --flim-model $flimmodel \
   #                              --sncut $sncut --line $line  --seed $seed -- $datevshot $config_file $out_vmax
 
done
