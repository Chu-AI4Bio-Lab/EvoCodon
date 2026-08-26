import math
import pytest
from evocodon.rest.profiles import centered_minmax_profile, compare_profiles

def test_profile_metrics_are_finite():
    target = [float(v) for v in range(10)]
    candidate = [v + 1.0 for v in target]
    metrics = compare_profiles(target, candidate, overlap_tolerance=2.0)
    assert metrics.mse == pytest.approx(1.0)
    assert metrics.pcc == pytest.approx(1.0)
    assert metrics.overlap == pytest.approx(1.0)
    assert math.isfinite(metrics.dtw)
