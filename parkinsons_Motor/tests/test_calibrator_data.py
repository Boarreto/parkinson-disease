"""Tests for loading the Fleming calibration data."""

import dataclasses

import numpy as np
import pytest

import parkinsons_Motor.brain_calibrator as calibrator

LFS_POINTER = (
    "version https://git-lfs.github.com/spec/v1\n"
    "oid sha256:1ca40573a0aa580c4809000d43417768bf2ab35be35c318b61bf3ff0c94bd2ad\n"
    "size 1742026\n"
)


def test_lfs_pointer_raises_clear_error(tmp_path, monkeypatch):
    (tmp_path / "Force_times.csv").write_text(LFS_POINTER)
    monkeypatch.setattr(calibrator, "_RESULTS", tmp_path)

    with pytest.raises(calibrator.CalibrationDataError, match="git lfs pull"):
        calibrator._csv("Force_times")


def test_real_csv_loads(tmp_path, monkeypatch):
    (tmp_path / "Force_times.csv").write_text("8.0e+03\n8.001e+03\n")
    monkeypatch.setattr(calibrator, "_RESULTS", tmp_path)

    data = calibrator._csv("Force_times")

    assert data is not None
    assert data.tolist() == pytest.approx([8000.0, 8001.0])


def test_shipped_data_is_not_lfs_pointers():
    # Guards against running the test suite on a checkout without LFS data.
    for path in sorted(calibrator._RESULTS.glob("*.csv")):
        calibrator._raise_if_lfs_pointer(path)


def _state_with_windows(n):
    # Windows differ only in t_s, so a test can tell which one came back.
    empty = calibrator.CalibratedBrainState()
    base = calibrator.get_window_at(empty, 0.0)
    state = calibrator.CalibratedBrainState()
    state.timeline = [dataclasses.replace(base, t_s=float(i)) for i in range(n)]
    return state


@pytest.mark.parametrize("idx", [0, 5, -1])
def test_get_window_idx_on_empty_timeline_raises_clear_error(idx):
    state = calibrator.CalibratedBrainState()

    with pytest.raises(ValueError, match="timeline is empty"):
        calibrator.get_window_idx(state, idx)


def test_get_window_at_on_empty_timeline_still_gives_a_default_window():
    # The two helpers differ on purpose: only the index lookup refuses an empty timeline.
    window = calibrator.get_window_at(calibrator.CalibratedBrainState(), 3.0)

    assert window.t_s == 3.0
    assert window.beta_arv == 0
    assert window.tremor_arv == 0
    assert window.semg_arv == 0
    assert window.dbs_amplitude_ma == 0
    assert window.dbs_pulse_width_ms == 0.06
    assert window.scheduler_class == 1
    assert window.scheduler_dbs_output == 0
    assert window.beta_ctrl_error == 0
    assert window.beta_ctrl_output == 0
    assert window.side_effect_load == 0
    assert window.force_amplitude == 0
    assert window.force_preserved == 0
    assert window.semg_raw_mean == 0
    assert window.disease_severity == 0
    assert window.beta_suppression == 0


@pytest.mark.parametrize(
    "t_s, expected_t_s",
    [
        (-5.0, 0.0),
        (0.0, 0.0),
        (0.4, 0.0),
        (0.6, 1.0),
        (1.0, 1.0),
        (1.49, 1.0),
        (1.51, 2.0),
        (2.0, 2.0),
        (10.0, 2.0),
    ],
)
def test_get_window_at_selects_nearest_timestamp(t_s, expected_t_s):
    state = _state_with_windows(3)

    assert calibrator.get_window_at(state, t_s).t_s == expected_t_s


@pytest.mark.parametrize(
    "idx, expected_t_s",
    [(0, 0.0), (1, 1.0), (2, 2.0), (-1, 0.0), (-4, 0.0), (3, 2.0), (99, 2.0)],
)
def test_get_window_idx_clamps_to_the_timeline(idx, expected_t_s):
    state = _state_with_windows(3)

    assert calibrator.get_window_idx(state, idx).t_s == expected_t_s


@pytest.mark.parametrize(
    "field_name, empty_value",
    [
        ("dbs_entrainment", np.empty((0, 0))),
        ("dbs_amplitudes_ma", np.array([])),
        ("dbs_pulse_widths_ms", np.array([])),
    ],
)
def test_query_dbs_effect_returns_zero_for_empty_grid_or_axes(field_name, empty_value):
    state = calibrator.CalibratedBrainState(
        dbs_entrainment=np.full((2, 2), 0.75),
        dbs_amplitudes_ma=np.array([0.0, 1.0]),
        dbs_pulse_widths_ms=np.array([0.06, 0.12]),
    )
    setattr(state, field_name, empty_value)

    assert calibrator.query_dbs_effect(state, 0.5, 0.09) == 0.0
