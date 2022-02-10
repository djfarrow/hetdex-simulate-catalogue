"""

Tests for the linewidth
module

"""

import pytest
from simcat.linewidth import LinewidthAssigner


def test_linewidth_assigner(datadir):

    fn = datadir.join("lw_cdf")
    lwa = LinewidthAssigner(fn)
    linewidths = lwa(10000)
    print(min(linewidths), max(linewidths))


