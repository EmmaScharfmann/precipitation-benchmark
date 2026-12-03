"""Lists the metrics the benchmark can score, with what each one answers.

uv run python scripts/list_metrics.py
"""

import logging

from precipitation_benchmark.evaluation.metrics import METRICS


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger = logging.getLogger("metrics")
    for name, metric in METRICS.items():
        needs = [
            label for flag, label in ((metric.requires_ensemble, "ensembles"), (metric.requires_grid, "maps")) if flag
        ]
        logger.info("%-16s %s%s", name, metric.description, f" ({', '.join(needs)} only)" if needs else "")


if __name__ == "__main__":
    main()
