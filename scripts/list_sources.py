"""Lists the forecasts and references of a sources file, with the period each one covers.

uv run python scripts/list_sources.py --config configs/sources.yaml
"""

import argparse
import logging

from precipitation_benchmark.config import parse_args_with_config
from precipitation_benchmark.data.inventory import describe_source


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sources.yaml")
    _, sources = parse_args_with_config(parser)
    logger = logging.getLogger("sources")
    for group in ("forecasts", "references"):
        logger.info("\n%s", group.capitalize())
        for name, source in sources[group].items():
            info = describe_source(source)
            if "error" in info:
                text = f"error: {info['error']}"
            elif "first" not in info:
                text = info["note"]
            else:
                text = f"{info['first']} to {info['last']}"
                if "members" in info:
                    text += f", {info['members']} member{'s' if info['members'] > 1 else ''}"
                if info["steps_hours"]:
                    text += f", steps of {'/'.join(f'{hours:g}' for hours in info['steps_hours'])} h"
                if "note" in info:
                    text += f" ({info['note']})"
            logger.info("  %-24s %s", name, text)


if __name__ == "__main__":
    main()
