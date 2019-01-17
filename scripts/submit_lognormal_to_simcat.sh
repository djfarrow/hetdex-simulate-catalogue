#~/bin/bash

# Generate input catalogues to Ariel's clustering code from lognormal mocks from Eiichiro's/Aniket's
# code. Apply a very simple model of the selection function based on a more complicated
# simulation. Can't use output FITs file as simhetdex input as already has radial sel func! 
# h_vmen should be 30G for normal cats


#$ -N oii_cats
#$ -S /bin/bash
#$ -P hetdex
#$ -l h_rt=8:00:00 
#$ -cwd
#$ -t 1-100:10
#$ -l h_vmem=30g

#  Used to be 8 hours limit in groups of 10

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
source activate py2.7

# hack to run off cluster
# SGE_TASK_ID=9999
# SGE_TASK_STEPSIZE=1

line=oii
lognormal_code_dir=/afs/ipp-garching.mpg.de/home/d/dfarrow/hetdex/code/lognormal_galaxies
processing_code=~/hetdex/code/simulate_catalogue/simcat/prepare_lognormal_cats.py

outputbase=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/log_normal_new_version_v5
outputcatdir=$outputbase/cats

outputdir=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/temp/task_${SGE_TASK_ID}_${line}/
mkdir $outputdir

# Compute range of realisations to run
startv=`expr ${SGE_TASK_ID}`
endv=`expr ${SGE_TASK_ID} + ${SGE_TASK_STEPSIZE} - 1`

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

for catn in $(seq ${startv} ${endv}); do

    echo "Generating catalogue "$catn" at "`date`  
 
    # Find the seeds from the config files
    seed=`grep "seed" $outputbase/${line}_noout.ini | awk '{print $3}'`

    # Define all the catalogue names
    root=`python -c "print('${line}_lognormal_rlz{:d}_seed{:d}'.format(${catn}, ${seed}))"`
    lognorm=$root".fits"
    process=$root"_processed.fits"
    nodups=$root"_processed_nodups.fits"

    # If output exists, skip
    if [ -f $outputcatdir/$process ]; then
       echo "File "$process" found! Skipping"
       continue
    fi

    # Run the lognormal galaxies code
    cd $outputdir
    # Copy over config files from output dir
    add_outputdir $outputbase/${line}_noout.ini ${line}.ini
    cp $outputbase/*ndens*.txt .
    cp $outputbase/rtoz.txt .
    python $lognormal_code_dir/run_lognormal_rlz.py ${line}.ini $catn $line

    #  Post process to add luminosities, SNR and EW 
    cd $outputdir/lognormal
    seed2=`generate_seed $seed $catn`
    python $processing_code --extended_output --add-ew --seed $seed2 -- $outputbase/common_configuration_stuff/${line}_universe.cfg $lognorm $outputcatdir/$process    

    # Remove duplicates (if mask has overlaps)
    #stilts tmatch1 in=$outputcatdir/$process out=$outputcatdir/$nodups matcher=exact values="ID" action=keep1

    #echo "python $processing_code --shot_range 0 5 --seed $seed2 -- $outputbase/${line}_simcat.cfg $lognorm $outputcatdir/$process"
    #python $processing_code --shot_range 0 5 --seed $seed2 -- $outputbase/${line}_simcat.cfg $lognorm $outputcatdir/$process    

    #python $processing_code --seed $seed2 -- $outputbase/${line}_simcat.cfg $lognorm $outputcatdir/$process    

    #rm $lognorm # clean up
done

rm -r $outputdir
