"""What each configured source holds: period, members and forecast steps."""

import numpy as np
import pandas as pd

from precipitation_benchmark.data.forecasts import open_catalog_dataset
from precipitation_benchmark.data.references import open_store


def time_range(dataset):
    """First and last time of a dataset, and how many, along `init_time` or `time`."""
    name = "init_time" if "init_time" in dataset.coords else "time"
    values = pd.DatetimeIndex(dataset[name].values)
    return {"first": f"{values[0]:%Y-%m-%d %H:%M}", "last": f"{values[-1]:%Y-%m-%d %H:%M}", "count": len(values)}


def step_hours(dataset):
    """Distinct lengths of the forecast steps, in hours."""
    if "lead_time" not in dataset.coords:
        return []
    hours = dataset.lead_time.values / np.timedelta64(1, "h")
    return sorted({float(step) for step in np.diff(hours)})


def describe_source(source):
    """Period, members and steps of a configured forecast or reference.

    Args:
        source (`dict`): the source's entry in `configs/sources.yaml`.

    Returns:
        `dict`: `first`, `last`, `count`, `steps_hours`, and for forecasts `members`; `note` for sources read on
        demand or with a later start for precipitation; `error` if the source cannot be opened or lacks its variable.
    """
    try:
        if "catalog" in source:
            dataset = open_catalog_dataset(source["catalog"])
        elif source.get("type") == "pardig":
            dataset = open_store(source["url"])
        else:
            return {"note": source.get("coverage", "read on demand; period not listed")}
        if source["variable"] not in dataset.data_vars:
            return {"error": f"no variable {source['variable']!r}"}
        info = {**time_range(dataset), "steps_hours": step_hours(dataset)}
        if "member_dim" in source or "kind" in source:  # forecasts
            info["members"] = dataset.sizes.get(source.get("member_dim", ""), 1)
        if "valid_from" in source:
            info["note"] = f"precipitation from {source['valid_from']}"
        return info
    except Exception as error:  # a source that cannot be opened should not stop the listing
        return {"error": f"{type(error).__name__}: {error}"[:160]}
