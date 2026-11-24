"""Scores precipitation forecasts against references, for every lead time, and draws the lead-time figures.

uv run python scripts/evaluate.py --config configs/smoke.yaml
uv run python scripts/evaluate.py --config configs/france.yaml --start 2025-10-01 --end 2025-10-31
"""

import logging
from pathlib import Path

from precipitation_benchmark.config import evaluation_parser, parse_args_with_config, read_config
from precipitation_benchmark.evaluation.benchmark import run
from precipitation_benchmark.visualization.plots import lead_time_figure


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    _, settings = parse_args_with_config(evaluation_parser(__doc__))
    table = run(settings, read_config(settings["sources"]))
    for reference in settings["references"]:
        if (table.reference == reference).any():
            path = Path(settings["output_dir"]) / f"lead_times_{reference}.png"
            lead_time_figure(table, reference).savefig(path, dpi=130)


if __name__ == "__main__":
    main()
