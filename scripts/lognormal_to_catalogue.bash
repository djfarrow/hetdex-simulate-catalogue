#~/bin/bash

#
# Generate input catalogues to Ariel's clustering code from lognormal mocks from Eiichiro's/Aniket's
# code. Support both EGS and HETDEX
#


# load modules and Python 
module purge
module load intel
source activate python2-vdat

#
# Inputs
#
startv=$1
endv=$2

# lognormal input stuff
lognormal_seed=$3 # seed used in lognormal cats
bias=$4 # bias used in lognormal cats
inputcatdir=$5

# Line choice (OII, LAE)
line=$6

# Mask Choice (EGS, HETDEX)
mask=$7

# Directory to output to
outputcatdir=$8

FLUX_LIMIT=/hetdex/data02/dfarrow/simulations/lognormal_sims/log_normal_end_to_end_v9/common_configuration_stuff/Line_flux_limit_5_sigma_baseline.dat
CODE_BASE=~/hetdex/code/simhetdex/simhetdex/misc
MANGLE_BIN=~/mangle2.2/bin


if [ "$mask" == "EGS" ]; then
    mask_info=/hetdex/data02/dfarrow/simulations/lognormal_sims/egs_mask_v1/egs.dat
    mask=/hetdex/data02/dfarrow/simulations/lognormal_sims/egs_mask_v1/mask_ps.ply
    ndens=0.0021252942005 # for 59.944 deg^2 area, for h=1.0 
elif [ "$mask" == "HETDEX" ]; then
    mask=/hetdex/data02/dfarrow/simulations/lognormal_sims/mask_v8/mask_psbu.ply
fi
 
#startv=`expr ${SGE_TASK_ID}`
#endv=`expr ${SGE_TASK_ID} + ${SGE_TASK_STEPSIZE} - 1`

# hack to save all output or not run on queue
export TMPDIR=$outputcatdir

for catn in $(seq ${startv} ${endv}); do

    echo "Generating catalogue "$catn" at "`date`  

    # Think of names to call everything 
    # Lognormal catalogues start at 0
    inputcattail=`python -c "print('rlz{:d}_Pnmax2048_b${bias}_tophat_Rs0.bin'.format(${catn}))"`
    inputcat="$inputcatdir/lognormal_is${seed}_"$inputcattail   
 
    cd $outputcatdir
    catname=`python -c "print('cat_{:04d}_full.dat'.format(${catn}))"`
    catname_cut=`python -c "print('cat_{:04d}_cut.dat'.format(${catn}))"` 
    catname_plusid=`python -c "print('cat_{:04d}_plusid.fits'.format(${catn}))"`
    catname_snr=`python -c "print('cat_{:04d}_snr.fits'.format(${catn}))"`

    # convert the input FORTRAN binary to FITS
    ~/hetdex/code/lognormal_binary_to_fits/binary_to_fits $inputcat $TMPDIR/lognormal_is${seed}_rlz${catn}_Pnmax2048_b${bias}_tophat_Rs0.fits

    if [ -f "$TMPDIR/lognormal_is${seed}_rlz${catn}_Pnmax2048_b${bias}_tophat_Rs0.fits" ]; then
        echo "Converted FORTRAN binary to FITs!"
        ls -lh $TMPDIR/lognormal_is${seed}_rlz${catn}_Pnmax2048_b${bias}_tophat_Rs0.fits
    else
        echo "Failed to convert file to FITS!"
        continue
    fi

    # Add ra, dec, redshift and flux. Only specify ra, dec and FOV for EGS as default is HETDEX
    if [ "$mask" == "EGS" ]; then
        python $CODE_BASE/prepare_lognormal_cats.py --line $line --ascii-out --ra-fov 2.0 --dec-fov 2.0 --deccen 52.8 --racen 215.0 \
                                                                                 $TMPDIR/lognormal_is${seed}_rlz${catn}_Pnmax2048_b${bias}_tophat_Rs0.fits $TMPDIR/$catname
    else
        python $CODE_BASE/prepare_lognormal_cats.py --line $line  --ascii-out $TMPDIR/lognormal_is${seed}_rlz${catn}_Pnmax2048_b${bias}_tophat_Rs0.fits $TMPDIR/$catname
    fi

    # Add equivalent width XXXX TO DO
    echo "Generated full, unmasked catalogue!"

    # Cut out the HETDEX mask
    $MANGLE_BIN/polyid $mask $TMPDIR/$catname $TMPDIR/polyids_${catn}.dat
    python ~/hetdex/code/choose_gals_with_polyid_keep_header.py  $TMPDIR/$catname $TMPDIR/polyids_${catn}.dat $TMPDIR/$catname_cut
 
    if [ "$mask" == "EGS" ]; then
        # Match to the mask information to add shot and IFU info
        java -jar ~/bin/stilts.jar tmatch2 in1=$TMPDIR/$catname_cut in2=$mask_info matcher=exact values1="polyid"  values2="polyid" ifmt1=ascii ifmt2=ascii find=best1 join=all1 out=$TMPDIR/$catname_plusid
    else
        # If full HETDEX just convert to FITS
        java -jar ~/bin/stilts.jar tcat in1=$TMPDIR/$catname_cut ifmt=ascii out=$TMPDIR/$catname_plusid
    fi

    python $CODE_BASE/generate_snrs_from_flim_curve.py --flimdirect $flux_limit $TMPDIR/$catname_plusid $catname_snr

    echo "All done with "$catn" at "`date`     

done
