"""Historical centered %MinMax profile and ReST comparison metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from evocodon.data.sequence import STANDARD_GENETIC_CODE, normalize_cds

try:
    from dtw import dtw as _dtw
except ImportError:  # pragma: no cover - exercised only in minimal installs
    _dtw = None


@dataclass(frozen=True)
class ProfileMetrics:
    mse: float
    pcc: float
    dtw: float
    similarity: float
    overlap: float
    profile_length: int
    dtw_backend: str

    def to_dict(self) -> dict:
        return asdict(self)


def amino_acid_frequency_stats(
    frequencies: dict[str, float],
    genetic_code: dict[str, str] = STANDARD_GENETIC_CODE,
) -> dict[str, tuple[float, float, float]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for codon, amino_acid in genetic_code.items():
        groups[amino_acid].append(float(frequencies.get(codon, 0.0)))
    return {
        amino_acid: (max(values), min(values), sum(values) / len(values))
        for amino_acid, values in groups.items()
        if values
    }


def centered_minmax_profile(
    cds: str,
    frequencies: dict[str, float],
    window_size: int = 18,
    genetic_code: dict[str, str] = STANDARD_GENETIC_CODE,
) -> list[float]:
    """Reproduce the centered -100..100 %MinMax definition used in Figure 5."""
    cds = normalize_cds(cds)
    codons = [cds[index:index + 3] for index in range(0, len(cds), 3)]
    if len(codons) < window_size:
        return []
    stats = amino_acid_frequency_stats(frequencies, genetic_code)
    values: list[float] = []
    for start in range(len(codons) - window_size + 1):
        actual = maximum = minimum = average = 0.0
        count = 0
        for codon in codons[start:start + window_size]:
            amino_acid = genetic_code.get(codon)
            if not amino_acid or amino_acid == "*":
                continue
            aa_max, aa_min, aa_average = stats[amino_acid]
            actual += float(frequencies.get(codon, 0.0))
            maximum += aa_max
            minimum += aa_min
            average += aa_average
            count += 1
        if count == 0:
            values.append(0.0)
            continue
        actual /= count
        average /= count
        denominator = ((maximum - average * count) / count) if actual > average else ((average * count - minimum) / count)
        value = ((actual - average) / denominator * 100.0) if denominator > 1e-9 else 0.0
        values.append(max(-100.0, min(100.0, value)))
    return values


def compare_profiles(
    target: list[float],
    candidate: list[float],
    overlap_tolerance: float = 15.0,
) -> ProfileMetrics:
    """Compare aligned profiles without silently truncating unequal curves."""
    if len(target) != len(candidate) or len(target) < 5:
        raise ValueError(
            f"Profiles must have equal length >=5, got target={len(target)}, candidate={len(candidate)}"
        )
    target_array = np.asarray(target, dtype=np.float64)
    candidate_array = np.asarray(candidate, dtype=np.float64)
    difference = candidate_array - target_array
    mse = float(np.mean(difference ** 2))
    if np.isclose(target_array.std(), 0.0) or np.isclose(candidate_array.std(), 0.0):
        pcc = -1.0
    else:
        pcc = float(np.corrcoef(candidate_array, target_array)[0, 1])
        if math.isnan(pcc):
            pcc = -1.0
    dtw_distance, backend = _normalized_dtw(candidate_array, target_array)
    # Profiles are bounded to [-100, 100].  This converts mean absolute error
    # into a transparent 0..1 similarity and defines overlap as the fraction of
    # aligned positions within the configured percentage-point tolerance.
    similarity = max(0.0, 1.0 - float(np.mean(np.abs(difference))) / 200.0)
    overlap = float(np.mean(np.abs(difference) <= overlap_tolerance))
    return ProfileMetrics(mse, pcc, dtw_distance, similarity, overlap, len(target), backend)


def _normalized_dtw(first: np.ndarray, second: np.ndarray) -> tuple[float, str]:
    if _dtw is not None:
        alignment = _dtw(first, second, keep_internals=False)
        return float(alignment.normalizedDistance), "dtw-python.normalizedDistance"

    # Deterministic fallback for minimal installs.  It is reported explicitly
    # in metadata and must not be relabelled as manuscript-aligned DTW.
    rows, columns = len(first), len(second)
    costs = np.full((rows + 1, columns + 1), np.inf, dtype=np.float64)
    costs[0, 0] = 0.0
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            local = abs(first[row - 1] - second[column - 1])
            costs[row, column] = local + min(
                costs[row - 1, column], costs[row, column - 1], costs[row - 1, column - 1]
            )
    return float(costs[rows, columns] / (rows + columns)), "python.absolute-distance-fallback"
