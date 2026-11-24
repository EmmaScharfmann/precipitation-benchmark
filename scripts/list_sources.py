"""Lists the forecasts and references of a sources file, with the initialisations available in each.

uv run python scripts/list_sources.py --config configs/sources.yaml
"""

import argparse
import logging

from precipitation_benchmark.config import parse_args_with_config, read_config
from precipitation_benchmark.data.forecasts import open_catalog_dataset


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sources.yaml")
    args, _ = parse_args_with_config(parser)
    sources = read_config(args.config)
    logger = logging.getLogger("sources")
    for group in ("forecasts", "references"):
        for name, source in sources[group].items():
            if "catalog" not in source:
                logger.info("%-24s %s", name, source["type"])
                continue
            dataset = open_catalog_dataset(source["catalog"])
            times = dataset["init_time" if "init_time" in dataset.coords else "time"].values
            members = dataset.sizes.get(source.get("member_dim", ""), 1)
            logger.info("%-24s %s to %s, %d members", name, str(times[0])[:16], str(times[-1])[:16], members)


if __name__ == "__main__":
    main()
