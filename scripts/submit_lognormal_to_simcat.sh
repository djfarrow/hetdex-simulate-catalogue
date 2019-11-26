#~/bin/bash

# Generate input catalogues to Ariel's clustering code from lognormal mocks from Eiichiro's/Aniket's
# code. Apply a very simple model of the selection function based on a more complicated
# simulation. Can't use output FITs file as simhetdex input as already has radial sel func! 
# h_vmen should be 30G for normal cats


#$ -N oii_cats
#$ -S /bin/bash
#$ -P hetdex
# Queues 8hr short, then 2 day standard (did 2 days before)
#$ -l h_rt=7:00:00
#$ -cwd
#$ -t 100-200
#$ -l h_vmem=40g
#$ -l h_rss=62g
#$ -l num_proc=4

## 12 hours limit in groups of 10
## 60GB was use of memory for OII catalogues, I used 80GB for LAE. 40HB for bias strip hires
## 30 min per OII cat
## hvmem includes swap usage

. /afs/ipp/.cs/anaconda/amd64_generic/3/5.3.0/etc/profile.d/conda.sh
CFITSIO=/afs/ipp-garching.mpg.de/home/d/dfarrow/cfitsio
CCFITS=/afs/ipp-garching.mpg.de/home/d/dfarrow/CCfits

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
conda activate /data/hetdex/u/dfarrow/conda-envs/py3

# hack to run off cluster
#SGE_TASK_ID=7777
#SGE_TASK_STEPSIZE=1

# To enforce thread limit(ish)
echo $OMP_NUM_THREADS
export OMP_NUM_THREADS=4

line=lae
lognormal_code_dir=/afs/ipp-garching.mpg.de/home/d/dfarrow/hetdex/code/lognormal_galaxies
processing_code=hetdex_mock_catalogue

outputbase=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/log_normal_new_version_v6
outputcatdir=$outputbase/cats


#outputbase=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/lognormal_hdr1_biasstrip_hires
#outputcatdir=$outputbase/cats

outputdir=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/temp/task_cat_${SGE_TASK_ID}_${line}/
mkdir $outputdir

# Compute range of realisations to run
echo $SGE_TASK_STEPSIZE
startv=`expr ${SGE_TASK_ID}`
endv=`expr ${SGE_TASK_ID} + ${SGE_TASK_STEPSIZE} - 1`

#startv=$1
#endv=$2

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
 
    # Find the seeds from the config files (remember to change `add_outputdir` line also)
    seed=`grep "seed" $outputbase/${line}_noout.ini | awk '{print $3}'`

    # Define all the catalogue names 
    root=`python -c "print('${line}_lognormal_rlz{:d}_seed{:d}'.format(${catn}, ${seed}))"`
    lognorm=$root".fits"
    process=$root"_processed.fits"
    nodups=$root"_processed_nodups.fits"

    # If output exists, skip
    if [ -f $outputcatdir/$process ]; then
    #if [ -f ${outputcatdir}/cat_${index}.dat ]; then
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

    # Convert to catalogue  (swap over for reruns)
    cd $outputdir/lognormal
    #cd $outputcatdir

    # Just copy over for cubes
    #python ~/hetdex/code/simulate_catalogue/scripts/add_single_los_rsd.py --lx 1500 $outputbase/common_configuration_stuff/lae_universe.cfg $lognorm "${outputcatdir}/cat_${index}.dat"

    #python ~/hetdex/code/simulate_catalogue/scripts/add_single_los_rsd.py $outputbase/common_configuration_stuff/lae_universe.cfg $lognorm "${outputcatdir}/cat_${index}.dat"
    #cp $outputdir/lognormal/$lognorm $outputcatdir

    #  Post process to add luminosities, SNR and EW 
    seed2=`generate_seed $seed $catn`
    $processing_code --extended_output --seed $seed2 -- $outputbase/common_configuration_stuff/${line}_universe.cfg $lognorm $outputcatdir/$process 

    # Remove duplicates (if mask has overlaps)
    #stilts tmatch1 in=$outputcatdir/$process out=$outputcatdir/$nodups matcher=exact values="ID" action=keep1

done

rm -r $outputdir
