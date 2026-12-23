"""Validate the calibration layer against the raw Fleming et al. (2023) model outputs.

The environment claims to be anchored to the Fleming motor-network simulation.
These tests recompute the calibrated quantities independently from the shipped
CSV/TXT files and check the calibrator reproduces them.
"""

import numpy as np
import pytest

import parkinsons_Motor.brain_calibrator as calibrator
from parkinsons_Motor.core.models import ParkinsonsMotorAction


def raw(name: str) -> np.ndarray:
    return np.loadtxt(calibrator._RESULTS / f"{name}.csv")


@pytest.fixture(scope="module")
def state() -> calibrator.CalibratedBrainState:
    return calibrator.calibrate()


def test_timeline_follows_the_symptom_sample_times(state) -> None:
    times = raw("Motor_Symptom_Sample_Times")
    assert len(state.timeline) == len(times) == 100
    np.testing.assert_allclose([w.t_s for w in state.timeline], times)
    assert np.all(np.diff(times) > 0)


@pytest.mark.parametrize(
    "field, csv",
    [
        ("beta_arv", "beta_ARV_Observer_values"),
        ("tremor_arv", "tremor_ARV_Observer_values"),
        ("semg_arv", "sEMG_ARV_Observer_values"),
    ],
)
def test_biomarkers_are_the_model_outputs_normalised_by_their_maximum(state, field, csv) -> None:
    values = raw(csv)
    expected = values / values.max()
    np.testing.assert_allclose([getattr(w, field) for w in state.timeline], expected, atol=1e-6)
    assert max(getattr(w, field) for w in state.timeline) == pytest.approx(1.0)


def test_entrainment_surface_matches_the_published_sweep(state) -> None:
    ent = np.loadtxt(calibrator._PARK_SEN / "Collaterals_Entrained_values.txt", delimiter=",")
    assert state.dbs_entrainment.shape == (12, 15)
    np.testing.assert_allclose(state.dbs_entrainment, ent / 100.0)  # percent -> fraction
    assert state.dbs_entrainment.min() >= 0.0
    assert state.dbs_entrainment.max() <= 1.0


def test_sweep_axes_match_the_action_space_bounds(state) -> None:
    """The action limits are exactly the range the Fleming sweep covers (no extrapolation)."""
    amps, pws = state.dbs_amplitudes_ma, state.dbs_pulse_widths_ms
    assert len(amps) == 12 and len(pws) == 15
    assert np.all(np.diff(amps) > 0) and np.all(np.diff(pws) > 0)
    fields = ParkinsonsMotorAction.model_fields
    amp_bounds = {m.__class__.__name__: m for m in fields["dbs_amplitude"].metadata}
    pw_bounds = {m.__class__.__name__: m for m in fields["dbs_pulse_width"].metadata}
    assert amps[0] == amp_bounds["Ge"].ge and amps[-1] == amp_bounds["Le"].le
    assert pws[0] == pytest.approx(pw_bounds["Ge"].ge) and pws[-1] == pytest.approx(
        pw_bounds["Le"].le
    )


def test_healthy_force_reference_matches_the_force_trace(state) -> None:
    # healthy_force_mn is the peak force of the full-resolution simulation; the shipped
    # trace is downsampled x100, so its maximum is within a few mN of that peak.
    assert state.healthy_force_mn == pytest.approx(raw("Force_amplitude_values").max(), rel=1e-4)
    assert all(0.0 <= w.force_preserved <= 1.0 for w in state.timeline)


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_non_finite_values_are_rejected_with_their_line(tmp_path, monkeypatch, bad) -> None:
    # The blank line checks that the reported number is the line in the file.
    (tmp_path / "beta_values.csv").write_text(f"0.1\n\n0.2\n{bad}\n0.3\n", encoding="utf-8")
    monkeypatch.setattr(calibrator, "_RESULTS", tmp_path)

    with pytest.raises(calibrator.CalibrationDataError) as exc:
        calibrator._csv("beta_values")

    message = str(exc.value)
    assert "beta_values.csv, line 4: non-finite value" in message
    assert repr(bad) in message


@pytest.mark.parametrize("name", ["Force_times", "Motor_Symptom_Sample_Times"])
def test_a_repeated_sample_time_is_rejected_with_its_line(tmp_path, monkeypatch, name) -> None:
    (tmp_path / f"{name}.csv").write_text("0.0\n0.5\n1.0\n0.5\n", encoding="utf-8")
    monkeypatch.setattr(calibrator, "_RESULTS", tmp_path)

    with pytest.raises(calibrator.CalibrationDataError) as exc:
        calibrator._csv(name)

    assert f"{name}.csv, line 4: duplicate sample time '0.5'" in str(exc.value)


def test_signal_values_may_repeat(tmp_path, monkeypatch) -> None:
    (tmp_path / "beta_values.csv").write_text("0.5\n0.5\n0.5\n", encoding="utf-8")
    monkeypatch.setattr(calibrator, "_RESULTS", tmp_path)

    data = calibrator._csv("beta_values")

    assert data is not None
    assert data.tolist() == [0.5, 0.5, 0.5]


@pytest.mark.parametrize("path", sorted(calibrator._RESULTS.glob("*.csv")), ids=lambda p: p.stem)
def test_shipped_calibration_files_pass_the_value_checks(path) -> None:
    assert calibrator._csv(path.stem) is not None
