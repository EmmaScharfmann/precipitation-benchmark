"""Scores precipitation forecasts against references, for every lead time, and draws the figures.

uv run python scripts/evaluate.py --config configs/france_month.yaml
uv run python scripts/evaluate.py --config configs/france.yaml --start 2025-10-01 --end 2025-10-31
"""

import json
import logging
from pathlib import Path

from precipitation_benchmark.config import evaluation_parser, parse_args_with_config, read_config
from precipitation_benchmark.evaluation.benchmark import run
from precipitation_benchmark.visualization import plots


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    _, settings = parse_args_with_config(evaluation_parser(__doc__))
    sources = read_config(settings["sources"])
    table = run(settings, sources)
    output = Path(settings["output_dir"])
    details = json.loads((output / "scores.json").read_text())
    single = [name for name in settings["forecasts"] if "member_dim" not in sources["forecasts"][name]]
    cell_km = 111.2 * settings["grid_degrees"]
    for reference in settings["references"]:
        if not (table.reference == reference).any():
            continue
        figures = {
            "lead_times": plots.lead_time_figure(table, reference, single_forecasts=single),
            "rank_histograms": plots.rank_histogram_figure(details, reference, 72),
            "reliability": plots.reliability_figure(details, reference, 72),
        }
        if table[table.reference == reference].score.str.startswith("fss_").any():
            figures["fss_scale"] = plots.fss_scale_figure(table, reference, cell_km=cell_km)
        for name, figure in figures.items():
            figure.savefig(output / f"{name}_{reference}.png", dpi=130)
    references = [name for name in settings["references"] if (table.reference == name).any()]
    baseline = settings.get("baseline_forecast") or settings["forecasts"][0]
    summary = {
        "rmse_by_reference": plots.score_by_reference_figure(table, "rmse_mm", references, title="RMSE of the mean"),
        "rmse_relative": plots.score_by_reference_figure(
            table, "rmse_mm", references, relative_to=baseline, title=f"RMSE of the mean, compared with {baseline}"
        ),
        "crps_by_reference": plots.score_by_reference_figure(table, "ensemble_crps_mm", references, title="CRPS"),
        "scorecard": plots.scorecard_figure(
            table, [f for f in settings["forecasts"] if f != baseline], references, baseline
        ),
        "performance_diagram": plots.performance_diagram(table, references),
        "rain_characteristics": plots.rain_characteristics_figure(table, references),
    }
    for name, figure in summary.items():
        figure.savefig(output / f"{name}.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
