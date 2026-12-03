"""YAML configuration with command-line overrides: command line > config file > parser default."""

import argparse
from pathlib import Path

import yaml


def read_config(path):
    """Reads a YAML file, merged over the file named in its `extends` key (relative to itself).

    Args:
        path (`str` or `Path`): the YAML file.

    Returns:
        `dict`: the merged settings; nested dictionaries are merged key by key.
    """
    path = Path(path)
    settings = yaml.safe_load(path.read_text()) or {}
    parent = settings.pop("extends", None)
    if parent is None:
        return settings
    return merge(read_config(path.parent / parent), settings)


def merge(base, override):
    """Recursively merges `override` into a copy of `base`."""
    result = dict(base)
    for key, value in override.items():
        result[key] = (
            merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
        )
    return result


def parse_args_with_config(parser, args=None):
    """Parses arguments whose defaults come from the YAML file given with `--config`.

    Keys of the file that match an argument become its default; the command line still overrides them. Keys without
    an argument (nested settings, source lists) are returned in the settings dictionary.

    Args:
        parser (`argparse.ArgumentParser`): the script's parser, which must define `--config`.
        args (`list(str)`, *optional*): arguments to parse instead of `sys.argv`.

    Returns:
        `tuple(argparse.Namespace, dict)`: the parsed arguments, and every setting with the command line applied.
    """
    known, _ = parser.parse_known_args(args)
    settings = read_config(known.config) if known.config else {}
    names = {action.dest for action in parser._actions}
    parser.set_defaults(**{key: value for key, value in settings.items() if key in names})
    parsed = parser.parse_args(args)
    return parsed, {**settings, **{key: value for key, value in vars(parsed).items() if value is not None}}


def optional_int(value):
    """An integer, or `None` for `none`, `null`, `native` or `all` (also when read from YAML)."""
    if value is None or str(value).lower() in ("none", "null", "native", "all"):
        return None
    return int(value)


def evaluation_parser(description):
    """Argument parser shared by the evaluation scripts."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/france.yaml", help="YAML settings")
    parser.add_argument("--region", help="name of a region in the settings")
    parser.add_argument("--start", help="first initialisation day, YYYY-MM-DD")
    parser.add_argument("--end", help="last initialisation day, YYYY-MM-DD")
    parser.add_argument("--accumulation_hours", help="window length in hours; 'native' keeps each model's steps")
    parser.add_argument("--forecasts", nargs="+", help="forecast names from the sources file")
    parser.add_argument("--references", nargs="+", help="reference names from the sources file")
    parser.add_argument("--metrics", nargs="+", help="metrics to score (all by default; see scripts/list_metrics.py)")
    parser.add_argument("--members", help="first members kept per ensemble; 'all' keeps all")
    parser.add_argument("--output_dir", help="folder for scores and figures")
    parser.add_argument("--cache_dir", help="folder for downloaded forecasts and observations")
    parser.add_argument("--workers", type=int, help="downloads run at the same time")
    return parser
