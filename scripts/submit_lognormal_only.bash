#~/bin/bash

#
# Wrapper for the lognormal code
#

#$ -N lognorm_only
#$ -S /bin/bash
#$ -P hetdex
# Was 12 Hr, 1Hr for cubes
#$ -l h_rt=7:00:00 
#$ -cwd
#$ -t 1-200:1
#$ -l h_vmem=40g

CCFITS=/afs/ipp-garching.mpg.de/home/d/dfarrow/CCfits
CFITSIO=/afs/ipp-garching.mpg.de/home/d/dfarrow/cfitsio

# load modules and Python 
module purge
module load intel
module load gcc 
module load fftw 
module load gsl
module load boost
module load jdk

export LD_LIBRARY_PATH=$GSL_HOME/lib/:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$GCC_HOME/lib64/:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CFITSIO/lib/:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CCFITS/lib/:$LD_LIBRARY_PATH
#conda activate /data/hetdex/u/dfarrow/conda-envs/py3

# To enforce thread limit(ish)
echo $OMP_NUM_THREADS
export OMP_NUM_THREADS=1


field="fall"
line=lae
lognormal_code_dir=/afs/ipp-garching.mpg.de/home/d/dfarrow/hetdex/code/lognormal_galaxies
processing_code=hetdex_mock_catalogue

outputbase=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/log_normal_new_version_v7
outputcatdir=$outputbase/cats_fixed_n

outputdir=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/temp/task_cat_${SGE_TASK_ID}_${line}/
mkdir $outputdir

# Compute range of realisations to run
echo $SGE_TASK_STEPSIZE
startv=`expr ${SGE_TASK_ID}`
endv=`expr ${SGE_TASK_ID} + ${SGE_TASK_STEPSIZE} - 1`

startv=$1
endv=$2

# Add the desired output directory to an ini file
function add_outputdir {
     cat $1 > $2
     echo "out_dir = ${outputdir}" >> $2
     }

# Generate a seed from the intial seed and the rlz number
function generate_seed {
    seed=`expr $1 + $2`
    echo $seed
}

for index in $(seq ${startv} ${endv}); do

    catn=$index
    #catn=`awk "NR==${index}" lae_fails` 

    echo "Generating catalogue "$catn" at "`date`  
 
    # Find the seeds from the config files
    seed=`grep "seed" $outputbase/${line}_noout_${field}.ini | awk '{print $3}'`

    # Define all the catalogue names
    root=`python -c "print('${line}_lognormal_rlz{:d}_seed{:d}'.format(${catn}, ${seed}))"`
    lognorm=$root".fits"

    # Run the lognormal galaxies code
    cd $outputdir
    # Copy over config files from output dir
    add_outputdir $outputbase/${line}_noout_${field}.ini ${line}.ini
    cp $outputbase/*ndens*.txt .
    cp $outputbase/rtoz.txt .
    python $lognormal_code_dir/run_lognormal_rlz.py ${line}.ini $catn $line

    mv lognormal/$lognorm $outputcatdir

done
rm -r $outputdir
