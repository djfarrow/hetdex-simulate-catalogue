#~/bin/bash

# Generate input catalogues to Ariel's clustering code 
# from lognormal mocks from Eiichiro's/Aniket's  code. 

#$ -N lae_spring
#$ -S /bin/bash
#$ -P hetdex
# Queues 8hr short, then 2 day standard (did 2 days before)
#$ -q standard
#$ -cwd
#$ -t 1-100:5
#$ -l h_vmem=50g
#$ -l h_rss=55g
#$ -l num_proc=1

## 12 hours limit in groups of 10
## 62GB for LAE
## 6GB only for the lognormal to simcat conversion
## More than that for Spring LAE
## 40GB for bias strip hires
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

# To enforce thread limit(ish)
echo $OMP_NUM_THREADS
export OMP_NUM_THREADS=1

# If field == cube - remember to set flags to false in lognormal galaxies and recompile!
field=fall
line=lae
lognormonly=F

# if lognormal cubes already run
outputbase=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/log_normal_new_version_v7
readymadedir=""
#readymadedir=$outputbase/raw_${line}_lognorm_${field}
# XXX _big has been stuck in a few places, watch out!
outputcatdir=$outputbase/cats_${field}_${line}_reruncheck
#outputcatdir=$outputbase/raw_${line}_lognorm_${field}

# stuff that rarely changes
lognormal_code_dir=/afs/ipp-garching.mpg.de/home/d/dfarrow/hetdex/code/lognormal_galaxies
processing_code=hetdex_mock_catalogue
outputdir=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/temp/task_cat_${SGE_TASK_ID}_${line}/

mkdir $outputdir

# Compute range of realisations to run
echo $SGE_TASK_STEPSIZE
startv=`expr ${SGE_TASK_ID}`
endv=`expr ${SGE_TASK_ID} + ${SGE_TASK_STEPSIZE} - 1`

# Hack to run off cluster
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
 
    # Find the seeds from the config files (remember to change `add_outputdir` line also)
    seed=`grep "seed" $outputbase/${line}_noout_${field}.ini | awk '{print $3}'`
    lbox=`grep "Lx" $outputbase/${line}_noout_${field}.ini | awk '{print $3}'`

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
    if [ "$readymadedir" == "" ]; then
        # Copy over config files from output dir
        add_outputdir $outputbase/${line}_noout_${field}.ini ${line}.ini
        cp $outputbase/*ndens*.txt .
        cp $outputbase/rtoz.txt .
        python $lognormal_code_dir/run_lognormal_rlz.py ${line}.ini $catn $line
        # Convert to catalogue 
        cd $outputdir/lognormal
    else
        lognorm="${readymadedir}/${lognorm}"
    fi

    if [ "$field" == "cube" ]; then
        # Add RSD for cubes
        #python ~/hetdex/code/simulate_catalogue/scripts/add_single_los_rsd.py --lx $lbox $outputbase/common_configuration_stuff/${line}_universe_fall.cfg $lognorm "${outputcatdir}/cat_${index}.dat"
        python ~/hetdex/code/simulate_catalogue/scripts/add_single_los_rsd.py --lx 901 $outputbase/common_configuration_stuff/${line}_universe_fall.cfg $lognorm "${outputcatdir}/cat_${index}.dat"
    else
        if [ "$lognormonly" == "T" ]; then
           mv $lognorm $outputcatdir
        else
            #  Post process to add luminosities, SNR and EW 
            seed2=`generate_seed $seed $catn`
            $processing_code --extended_output --seed $seed2 -- $outputbase/common_configuration_stuff/${line}_universe_${field}.cfg $lognorm $outputcatdir/$process 
        fi
    fi 

    # Remove duplicates (if mask has overlaps)
    #stilts tmatch1 in=$outputcatdir/$process out=$outputcatdir/$nodups matcher=exact values="ID" action=keep1

done

#rm -r $outputdir
