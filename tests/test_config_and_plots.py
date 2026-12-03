"""Settings with overrides, and the scorecard comparison of frequency biases."""

import pytest

from precipitation_benchmark.config import evaluation_parser, parse_args_with_config


def test_command_line_overrides_file_which_extends_another(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "region: france\naccumulation_hours: 6\nperiod: {start: '2025-01-01', end: '2025-01-31'}\n"
    )
    (tmp_path / "child.yaml").write_text("extends: base.yaml\nperiod: {end: '2025-01-10'}\nmembers: 5\n")
    _, settings = parse_args_with_config(
        evaluation_parser("test"), ["--config", str(tmp_path / "child.yaml"), "--accumulation_hours", "native"]
    )
    assert settings["period"] == {"start": "2025-01-01", "end": "2025-01-10"}
    assert settings["accumulation_hours"] == "native" and settings["members"] == 5 and settings["region"] == "france"


def test_scorecard_compares_frequency_bias_by_distance_to_one():
    from precipitation_benchmark.visualization.plots import improvement

    # Baseline predicts heavy rain at 60% of the observed frequency; the forecast at 30%: 0.3 further from 1.
    value, significant, label = improvement("frequency_bias_20mm", -0.3, 0.6, -0.35, -0.25)
    assert value == pytest.approx(-0.3) and significant and label == "-0.30"
    # A baseline above 1 (1.4): predicting less often (1.2) is better.
    value, significant, _ = improvement("frequency_bias_20mm", -0.2, 1.4, -0.25, -0.15)
    assert value == pytest.approx(0.2) and significant
    # An interval that crosses a bias of 1 is not called significant.
    assert not improvement("frequency_bias_20mm", 0.3, 0.9, 0.05, 0.5)[1]
    # Errors stay in percent of the baseline, lower is better.
    assert improvement("brier_20mm", -0.002, 0.02, -0.003, -0.001)[2] == "+10%"
