#
# Generate a "runfile" containing commands to be
# run to generate the random catalogue.

# all caps
line=LAE
# Actually now this runs for a 
# variety of S/N cuts
sncut=6.0

# default is 20
mult=40 

field=cosmos       #dex-fall
list=shotlist_${field}_5.0.1.txt
nshots=`wc ${list} | awk '{print $1}'`
flimmodel="v5_simple"

echo "Identified that there are ${nshots} shots"

outputbase=randoms_${line}_${flimmodel}_${field}
outputbase_vmax=vmax_${sncut}_${flimmodel}_${field}

# list of job numbers to repeat
REDOLIST=$outputbase/redo

# Config
if [ "$line" == "LAE" ] 
then
    #SEED_BASE=573 # For LAEs Spring
    SEED_BASE=9657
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

# Compute range of realisations to run
echo "CONFIG ", $config_file
echo ${list}

for i in $(seq 1 ${nshots})
do
   seed=`expr ${SEED_BASE} + ${i}`

   dateshot=`head -n ${i} ${list} | tail -n 1`
   # MS Co-Pilot (2025) written awk code below
   datevshot=`echo $dateshot | awk '{print substr($0, 1, 8) "v" substr($0, length($0)-2)}'`

   out="${outputbase}/${datevshot}.fits"
   out_vmax="${outputbase_vmax}/"

   echo "hetdex_mock_catalogue --seed $seed --flim-model $flimmodel --mult $mult \
--input-mode on-the-fly --compl-model on-the-fly \
-- $config_file $datevshot  $out" >> run_randoms_${line}_${field}

   #echo "python compute_effective_volume.py --flim-model $flimmodel \
#--sncut $sncut --line $line  --seed $seed \
#-- $datevshot $config_file $out_vmax" >> run_vmax_${line}_${field}
 
done
