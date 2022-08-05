#~/bin/bash

# Generate input catalogues to Ariel's clustering code 
# from lognormal mocks from Eiichiro's/Aniket's  code. 

#$ -N lae_spring
#$ -S /bin/bash
#$ -P hetdex
#$ -q hetdex
#$ -cwd
#$ -t 1-5
#$ -l h_vmem=12g
#$ -l h_rss=13g
#$ -l num_proc=1

## 12 hours limit in groups of 10
## 90GB and 92GB for LAE run_lognorm_box
## 6GB only for LAE run_catalogues
## More than that for Spring LAE
## num_proc 8 for run_lognorm_box
## num_proc 1 for run_catalogues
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

# Compute range of realisations to run
echo $SGE_TASK_STEPSIZE
startv=`expr ${SGE_TASK_ID}`
endv=`expr ${SGE_TASK_ID} + ${SGE_TASK_STEPSIZE} - 1`

# Hack to run off cluster
startv=$1
endv=$2
NSLOTS=8

# To enforce thread limit(ish)
echo $OMP_NUM_THREADS
export OMP_NUM_THREADS=$NSLOTS

# If field == cube - remember to set flags to false in lognormal 
# galaxies and recompile!
field=spring
line=lae
flimmodel="v4"

# Options of what to run 
# (can all to T - but not efficient use of CPU)
run_lognorm_box=T
run_catalogues=T
combine_shots=F

# Output locations
outputbase=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/log_normal_cov_mocks
rawoutputcatdir=$outputbase/cats_${field}_${line}_raw
outputcatdir=$outputbase/cats_${field}_${line}
outputdensdir=$outputbase/density_${field}_${line}


# stuff that rarely changes
lognormal_code_dir=/afs/ipp-garching.mpg.de/home/d/dfarrow/hetdex/code/lognormal_galaxies
processing_code=hetdex_mock_catalogue
outputdir=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/temp/task_cat_${SGE_TASK_ID}_${line}_${field}/
shot_list=$outputbase/common_configuration_stuff/${field}_datevshot
#shot_list=$outputbase/missed_shots

# Do everything in a temporary folder here
outputdir=/data/hetdex/u/dfarrow/hetdex_simulations/lognormal_sims/temp/task_cat_${startv}_${line}_${field}/
mkdir $outputdir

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
    lognorm_dens="lae_density_lognormal_rlz${catn}.bin"
    process=$root"_processed.fits"

    # If output exists, skip
    if [ -f $outputcatdir/$process ]; then
       echo "File "$process" found! Skipping"
       continue
    fi

    # Run the lognormal galaxies code
    cd $outputdir
    pwd
    if [ "$run_lognorm_box" == "T" ]; then
        # Copy over config files from output dir
        add_outputdir $outputbase/${line}_noout_${field}.ini ${line}.ini
        cp $outputbase/*ndens*.txt .
        cp $outputbase/rtoz.txt .
        python $lognormal_code_dir/run_lognormal_rlz.py ${line}.ini $catn $line
        # Convert to catalogue 
        cd $outputdir/lognormal
        #cp $lognorm_dens $outputdensdir
        cp $lognorm $rawoutputcatdir
        cd ..
    fi

    # Now the lognormal catalogue has moved ...
    lognorm="${rawoutputcatdir}/${lognorm}"

    if [ "$field" == "cube" ]; then
        # Add RSD for cubes
        python ~/hetdex/code/simulate_catalogue/scripts/add_single_los_rsd.py --lx $lbox \
            $outputbase/common_configuration_stuff/${line}_universe_fall.cfg $lognorm  \
            "${outputcatdir}/cat_${index}.dat"
    else
        if [ "$run_catalogues" == "T" ]; then

            # XXX this has to be redone! ---- WHY?
            #  Post process to add luminosities, SNR and EW 
            seed2=`generate_seed $seed $catn`
  
            echo $lognorm
            for datevshot in `cat $shot_list`
            do
                $processing_code --seed $seed2 --input-mode lognorm --compl-model on-the-fly \
                                 --lae-lines-only --flim-model $flimmodel\
                                 --datevobs $datevshot $outputbase/common_configuration_stuff/${line}_universe_${field}.cfg \
                                 $lognorm "${datevshot}.fits"
            done
        fi

        if [ "$combine_shots" == "T" ]; then
 
           # Combine the individual shots
           pwd
           ls 2*fits > comb.lis
           nshots=`wc comb.lis | awk '{print $1}'`
           nshotstot=`wc $shot_list | awk '{print $1}'`

           if [ "$nshots" != "$nshotstot" ]; then
              echo "Not enough output files! Found ${nshots} need ${nshotstot} Aborting!"
           else
              echo "All output files found. Combining!"
              stilts tcat in=@comb.lis out=${outputcatdir}/$process
              if  [ "$?" == 0 ] && [ -s "${outputcatdir}/$process" ]; then
                  echo "Success! Cleaning up"
                  #rm -r $outputdir
              fi
              
           fi
        fi
    fi 
done
