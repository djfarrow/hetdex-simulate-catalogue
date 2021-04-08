"""
Output where lines redshift out of 
HETDEX bandpass

"""

LAE = 1215.668
OII = 3727.45
NeIII = 3869.00
H_beta = 4861.32
OIII4959 = 4958.91
OIII5007 = 5006.84

wmax = 4.5*LAE

for name, line in zip(["NeIII", "H_beta", "OIII4959", "OIII5007"], [NeIII, H_beta, OIII4959, OIII5007]):
    zoii = wmax/line - 1.0
    zlae = (1.0 + zoii)*OII/LAE - 1.0

    print(name, zlae)





