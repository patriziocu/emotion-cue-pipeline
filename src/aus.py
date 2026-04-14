"""OpenFace AU ↔ ontology-cue bridge, plus a MOSEI loader stub.

The CMU-MOSEI corpus ships per-frame OpenFace 2.0 AUs in .csd files. This
module provides:

- `AU_TO_CUE`: mapping from OpenFace AU codes to ontology cue names.
- `build_au_to_cue_matrix`: reshape a per-frame AU dataframe into the
  (n_windows, n_cues) activation matrix the segmentation pipeline expects,
  leaving vocal and postural cue columns at a realistic baseline.
- `load_mosei_openface`: attempt to fetch / open the MOSEI OpenFace2 .csd
  via the CMU Multimodal SDK. Returns None cleanly on any fetch failure so
  sandboxed environments can fall back to the synthetic stand-in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# AU ↔ cue mapping
# ---------------------------------------------------------------------------

# OpenFace 2.0 Action Unit codes → ontology cue names.
# Two AUs (AU20 / AU25) map *approximately* to the nearest ontology cue —
# the ontology deliberately doesn't distinguish at that resolution.
AU_TO_CUE: dict[str, str] = {
    "AU01": "inner_brow_raise",
    "AU02": "brow_raise",
    "AU04": "brow_furrow",
    "AU05": "eye_widening",
    "AU07": "eye_narrowing",
    "AU09": "nose_wrinkle",
    "AU12": "lip_corner_pull_up",
    "AU15": "lip_corner_pull_down",
    "AU17": "chin_raise",
    "AU20": "lip_press",       # approx — AU20 is lip stretcher
    "AU23": "lip_tightening",
    "AU25": "jaw_drop",        # approx — AU25 is lips part
    "AU26": "jaw_drop",
    "AU45": "rapid_blinking",
}


def au_to_cue_table() -> list[tuple[str, str]]:
    """Return the mapping as a list of (au, cue) pairs for pretty-printing."""
    return list(AU_TO_CUE.items())


# ---------------------------------------------------------------------------
# Reshaping AU dataframes into the cue-activation matrix
# ---------------------------------------------------------------------------

def build_au_to_cue_matrix(
    au_array: np.ndarray,
    au_column_names: list[str],
    cue_names: list[str],
    frame_rate_hz: float,
    window_s: float = 2.0,
    baseline: float = 0.15,
    au_normalization: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool per-frame OpenFace AUs into 2-second cue activations.

    Parameters
    ----------
    au_array : np.ndarray
        Per-frame AU intensities, shape (n_frames, n_au_columns). OpenFace
        outputs intensities in [0, 5]; we divide by `au_normalization` to
        get [0, 1].
    au_column_names : list[str]
        Column labels corresponding to `au_array`'s second axis — e.g.
        ``["AU01_r", "AU02_r", ...]``. The trailing ``_r`` / ``_c`` suffix
        is stripped to match `AU_TO_CUE`.
    cue_names : list[str]
        The flat ontology cue list; defines the output column
        order and identifies which entries get AU-derived values vs baseline.
    frame_rate_hz : float
        MOSEI clips are typically ~30 Hz.
    window_s : float
        Pooling window (seconds). 2 s matches the pipeline's default.
    baseline : float
        Background value for non-facial cues (vocal, postural) and for any
        facial cues not covered by an OpenFace AU (e.g. `gaze_fixation`).
    au_normalization : float
        Divisor applied to raw AU intensities to rescale to [0, 1].
    """
    if au_array.ndim != 2:
        raise ValueError(f"expected (n_frames, n_au) array, got {au_array.shape}")

    frames_per_window = max(1, int(round(frame_rate_hz * window_s)))
    n_windows = au_array.shape[0] // frames_per_window
    if n_windows == 0:
        raise ValueError(
            f"clip too short: {au_array.shape[0]} frames, "
            f"need ≥ {frames_per_window} for one {window_s}s window"
        )

    # Mean-pool AUs across each window, scale to [0, 1]
    pooled = au_array[: n_windows * frames_per_window].reshape(
        n_windows, frames_per_window, -1
    ).mean(axis=1) / au_normalization
    pooled = np.clip(pooled, 0.0, 1.0)

    # Build an (n_windows, n_cues) matrix filled with baseline, then slot in
    # pooled AU values wherever the column name maps via AU_TO_CUE.
    cue_index = {c: i for i, c in enumerate(cue_names)}
    cue_matrix = np.full((n_windows, len(cue_names)), baseline)

    for au_col_idx, au_col in enumerate(au_column_names):
        au_key = au_col.split("_")[0].upper()  # "AU04_r" → "AU04"
        cue_name = AU_TO_CUE.get(au_key)
        if cue_name is None:
            continue
        if cue_name not in cue_index:
            continue
        # np.maximum so multiple AUs pointing at the same cue (AU25/AU26 →
        # jaw_drop) don't cancel — we take the stronger evidence.
        ci = cue_index[cue_name]
        cue_matrix[:, ci] = np.maximum(cue_matrix[:, ci], pooled[:, au_col_idx])

    time_axis = np.array(
        [(i + 0.5) * window_s for i in range(n_windows)], dtype=float
    )
    return cue_matrix, time_axis


# ---------------------------------------------------------------------------
# Loader (best-effort; returns None on failure)
# ---------------------------------------------------------------------------

def load_mosei_openface(
    cache_dir: Path | str,
    timeout_s: float = 10.0,
) -> Any | None:
    """Try to open the MOSEI OpenFace 2.0 feature file.

    Returns the ``mmdataset`` object on success, ``None`` on any failure
    (SDK not installed, network unreachable, file corrupt). The caller is
    expected to fall back to a synthetic stand-in in that case.
    """
    import socket

    try:
        from mmsdk import mmdatasdk  # type: ignore
    except ImportError:
        return None

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Enforce a short socket timeout so sandboxes without outbound network
    # fail fast instead of hanging for the SDK's default timeout.
    default_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(timeout_s)
    try:
        url = (
            "http://immortal.multicomp.cs.cmu.edu/CMU-MOSEI/"
            "visual/CMU_MOSEI_VisualOpenFace2.csd"
        )
        recipe = {"openface": url}
        dataset = mmdatasdk.mmdataset(recipe, cache_dir.as_posix())
        return dataset
    except Exception:  # noqa: BLE001 — we want any failure to fall back
        return None
    finally:
        socket.setdefaulttimeout(default_timeout)
