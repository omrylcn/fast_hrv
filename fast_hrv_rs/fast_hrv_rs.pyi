"""Type stubs for the `fast_hrv_rs` extension module (PyPI package `fast-hrv`).

Intervals are NN / RR intervals in milliseconds, positions are R-peak sample positions (float,
sub-sample allowed), indices are integer sample indices.
"""
from typing import Any, Optional, TypedDict, final

import numpy as np
import numpy.typing as npt

__version__: str
__all__ = [
    "LiveEcg",
    "__version__",
    "apen",
    "compute_quality",
    "concordance",
    "cusum",
    "dfa_alpha1",
    "ecg_clean",
    "ewma",
    "exclusion",
    "find_peaks",
    "fix_peaks",
    "hrv",
    "hrv_metrics",
    "hrv_with_preset",
    "mean",
    "metric_catalogue",
    "motion_context",
    "pnn20",
    "pnn50",
    "poincare_csi",
    "poincare_sd1",
    "poincare_sd2",
    "process_ecg",
    "rmssd",
    "robust_z",
    "rolling",
    "sampen",
    "sdnn",
    "smoothness_priors",
    "std",
    "swc",
    "window_report",
]

_FloatArray = npt.NDArray[np.float64]
_IntArray = npt.NDArray[np.int64]
_BoolArray = npt.NDArray[np.bool_]

class _MetricVerdict(TypedDict):
    value: float
    verdict: str  # "valid" | "warning" | "suppressed"
    reasons: list[str]

class _WindowReport(TypedDict):
    duration_s: float
    n_beats: int
    n_corrected: int
    longest_corrected_run: int
    artifact_ratio: float
    metrics: dict[str, _MetricVerdict]

# --- ECG processing -----------------------------------------------------------------------------

def ecg_clean(signal: npt.ArrayLike, sampling_rate: int) -> _FloatArray: ...
def find_peaks(signal: npt.ArrayLike, sampling_rate: int) -> _IntArray: ...
def fix_peaks(peaks: npt.ArrayLike, sampling_rate: int) -> tuple[_IntArray, dict[str, Any]]: ...
def compute_quality(
    ecg_cleaned: npt.ArrayLike, rpeaks: npt.ArrayLike, sampling_rate: int
) -> tuple[_FloatArray, _FloatArray]: ...
def process_ecg(
    signal: npt.ArrayLike, sampling_rate: int, correct_artifacts: bool = True
) -> dict[str, Any]: ...

# --- single metrics (NN intervals, ms) ----------------------------------------------------------

def rmssd(rr: npt.ArrayLike) -> float: ...
def sdnn(rr: npt.ArrayLike) -> float: ...
def mean(data: npt.ArrayLike) -> float: ...
def std(data: npt.ArrayLike, ddof: int) -> float: ...
def pnn50(rr: npt.ArrayLike) -> float: ...
def pnn20(rr: npt.ArrayLike) -> float: ...
def apen(data: npt.ArrayLike, m: int, r: float) -> float: ...
def sampen(data: npt.ArrayLike, m: int, r: float) -> float: ...
def dfa_alpha1(rr: npt.ArrayLike) -> float: ...
def poincare_sd1(rr: npt.ArrayLike) -> float: ...
def poincare_sd2(rr: npt.ArrayLike) -> float: ...
def poincare_csi(rr: npt.ArrayLike) -> float: ...
def hrv_metrics(rr: npt.ArrayLike) -> dict[str, float]: ...

# --- full metric set, presets, window report, detrending ---------------------------------------

def hrv(rr: npt.ArrayLike) -> dict[str, float]:
    """Every metric of the catalogue, `{name: value}`; NaN where it cannot be computed."""

def metric_catalogue() -> dict[str, dict[str, Any]]:
    """Per metric: domain, unit, min_s, recommended_s, strict_min_s, max_artifact_ratio."""

def hrv_with_preset(rr: npt.ArrayLike, preset: str) -> tuple[dict[str, float], dict[str, Any]]:
    """`preset`: "task_force", "kubios_like" or "neurokit". Returns (metrics, provenance)."""

def window_report(
    rr: npt.ArrayLike,
    corrected: Optional[npt.ArrayLike] = None,
    respiration_bpm: Optional[float] = None,
) -> _WindowReport: ...
def smoothness_priors(x: npt.ArrayLike, lam: float) -> _FloatArray: ...

# --- artifact handling on R-peak positions ------------------------------------------------------

def exclusion(
    positions: npt.ArrayLike,
    sampling_rate: float,
    alpha: Optional[float] = None,
    physiological_rr_s: Optional[tuple[float, float]] = None,
) -> dict[str, Any]:
    """Keys: nn_ms, nn_valid, time, kept_count, kept_share, artifact_ratio, ectopy_ratio."""

def concordance(positions: npt.ArrayLike, sampling_rate: float) -> dict[str, Any]:
    """Kubios correction vs exclusion: metrics {name: {corrected, excluded, rel_diff}}, max_rel_diff, counts."""

# --- personal baseline statistics ---------------------------------------------------------------

def robust_z(x: float, reference: npt.ArrayLike) -> float: ...
def rolling(
    days: npt.ArrayLike, values: npt.ArrayLike, window_days: int, min_periods: int, stat: str
) -> _FloatArray:
    """`stat`: "mean", "median" or "cv"; `days` are integer day indices, non-decreasing."""

def swc(reference: npt.ArrayLike, method: str, k: float) -> tuple[float, float, float, float]:
    """`method`: "sd" (k × SD) or "percent" (k % of the mean). Returns (swc, low, mean, high)."""

def ewma(x: npt.ArrayLike, lam: float) -> _FloatArray: ...
def cusum(z: npt.ArrayLike, k: float, h: float) -> dict[str, Any]:
    """Keys: upper, lower, alarms (list of (index, "up" | "down"))."""

# --- accelerometer ------------------------------------------------------------------------------

def motion_context(xyz: npt.ArrayLike, reference: Optional[tuple[float, float, float]] = None) -> dict[str, Any]:
    """`xyz`: (n, 3) array in g. Activity is "rest", "light", "active" or "unknown"."""

# --- live pipeline ------------------------------------------------------------------------------

@final
class LiveEcg:
    """Causal filter → streaming R-peak detection → live HRV windows, fed packet by packet.

    Each call returns {"peaks": new R-peak positions, "windows": finished windows}; a window has
    "end_s", "n_beats", "n_removed" and the keys of `_WindowReport`. Equal to the batch computation for
    any packet size.
    """

    def __new__(
        cls,
        sampling_rate: float,
        window_s: float = 60.0,
        step_s: float = 10.0,
        context_s: float = 60.0,
        notch_hz: Optional[float] = None,
    ) -> "LiveEcg": ...
    def push(self, samples: npt.ArrayLike) -> dict[str, Any]: ...
    def gap(self, next_index: int) -> dict[str, Any]:
        """Samples were lost; the next pushed sample has absolute index `next_index`."""
    def flush(self) -> dict[str, Any]: ...
    def next_index(self) -> int: ...
