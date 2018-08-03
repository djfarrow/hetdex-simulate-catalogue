import matplotlib.pyplot as plt

from numpy import arange, ones
from mpmath import gammainc as gammainc_mpmath
from simcat.bayesian_classification import gamma_integral_limits


s = -0.65
lower_lims = arange(10, 40, 1)
upper_lines = ones(len(lower_lims))*40.0

ratios = []
for lower, upper in zip(lower_lims, upper_lines):
    mpm_result = gammainc_mpmath(s, lower, upper)
    danny_result = gamma_integral_limits([s], [lower], [upper])
    

    ratios.append(mpm_result/danny_result)

plt.subplot(121)
plt.plot(lower_lims[:16], ratios[:16], 'k-')
plt.ylabel("Incomplete Gamma Func MPM/Danny")
plt.xlabel("Lower integration Limit")

plt.subplot(122)
plt.plot(lower_lims[16:], ratios[16:], 'k-')
plt.xlabel("Lower integration Limit")

plt.show()
