"""Figures of scores: against lead time, FSS against scale, rank histograms and reliability diagrams."""

import numpy as np
import pandas as pd


DEFAULT_SCORES = (
    ("ensemble_crps_mm", "CRPS (mm)"),
    ("rmse_mm", "RMSE of the mean (mm)"),
    ("brier_1mm", "Brier score, ≥1 mm"),
    ("ets_1mm", "ETS ≥1 mm"),
    ("sedi_10mm", "SEDI ≥10 mm"),
    ("frequency_bias_1mm", "Frequency bias ≥1 mm"),
    ("roc_area_1mm", "ROC area ≥1 mm"),
    ("spread_skill_ratio", "Spread / skill"),
    ("fss_1mm_5cells", "FSS ≥1 mm, 5-cell window"),
)


def _panels(count, columns=3, width=5.0, height=3.4):
    import matplotlib.pyplot as plt

    lines = -(-count // columns)
    figure, axes = plt.subplots(lines, columns, figsize=(width * columns, height * lines), squeeze=False)
    for ax in list(axes.flat)[count:]:
        ax.set_visible(False)
    return figure, list(axes.flat)


def lead_time_figure(table, reference, scores=DEFAULT_SCORES, single_forecasts=()):
    """One panel per score, one line per forecast with its confidence interval, against lead time.

    Args:
        table (`pd.DataFrame`): rows of `scores.csv`.
        reference (`str`): reference to show.
        scores (`tuple`, *optional*, defaults to `DEFAULT_SCORES`): `(score, title)` pairs.
        single_forecasts (`tuple(str)`, *optional*): forecasts drawn dashed, since probabilistic scores favour
            ensembles over them.
    """
    rows = table[table.reference == reference]
    shown = [(score, title) for score, title in scores if (rows.score == score).any()]
    figure, axes = _panels(len(shown))
    for ax, (score, title) in zip(axes, shown):
        for forecast, values in rows[rows.score == score].groupby("forecast"):
            values = values.sort_values("lead_time_hours")
            days = values.lead_time_hours / 24
            style = "--" if forecast in single_forecasts else "-"
            line = ax.plot(days, pd.to_numeric(values.value), style, marker=".", label=forecast)[0]
            if "low" in values:
                ax.fill_between(
                    days, values.low.astype(float), values.high.astype(float), color=line.get_color(), alpha=0.15
                )
        ax.set(title=title, xlabel="lead time (days)")
    axes[0].legend(fontsize=8)
    figure.suptitle(f"Against {reference} (shading: confidence interval)")
    figure.tight_layout()
    return figure


def fss_scale_figure(table, reference, threshold="1mm", lead_times_hours=(24, 72, 120), cell_km=27.8):
    """FSS against window size, one panel per lead time, one line per forecast."""
    rows = table[(table.reference == reference) & table.score.str.startswith(f"fss_{threshold}_")]
    figure, axes = _panels(len(lead_times_hours))
    for ax, lead in zip(axes, lead_times_hours):
        selected = rows[rows.lead_time_hours == lead].copy()
        selected["cells"] = selected.score.str.extract(r"_(\d+)cells$")[0].astype(int)
        for forecast, values in selected.groupby("forecast"):
            values = values.sort_values("cells")
            ax.plot(values.cells * cell_km, values.value.astype(float), marker=".", label=forecast)
        ax.set(title=f"FSS ≥{threshold[:-2]} mm, day {lead / 24:g}", xlabel="window (km)", ylim=(0, 1))
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    return figure


def rank_histogram_figure(details, reference, lead_time_hours):
    """Rank histograms of the ensembles: flat when the spread is right, U-shaped when it is too small."""
    entries = {
        key.split("|")[0]: value["rank_histogram"]
        for key, value in details.items()
        if key.endswith(f"|{reference}|{lead_time_hours}") and "rank_histogram" in value
    }
    figure, axes = _panels(len(entries), width=4.0, height=3.0)
    for ax, (forecast, counts) in zip(axes, entries.items()):
        counts = np.asarray(counts, dtype=float)
        ax.bar(np.arange(len(counts)), counts / counts.sum() * len(counts))
        ax.axhline(1, color="k", lw=0.8)
        ax.set(title=forecast, xlabel="rank of the observation", ylabel="relative frequency")
    figure.suptitle(f"Rank histograms against {reference}, day {lead_time_hours / 24:g}")
    figure.tight_layout()
    return figure


def reliability_figure(details, reference, lead_time_hours, threshold="1mm"):
    """Observed frequency against forecast probability of exceeding a threshold, one line per forecast."""
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(figsize=(4.5, 4.5))
    for key, value in details.items():
        if not key.endswith(f"|{reference}|{lead_time_hours}"):
            continue
        table = value["reliability"][f"reliability_{threshold}"]
        pairs = [(p, o) for p, o in zip(table["forecast_probability"], table["observed_frequency"]) if p is not None]
        if pairs:
            ax.plot(*zip(*pairs), marker="o", label=key.split("|")[0])
    ax.plot([0, 1], [0, 1], "k:")
    ax.set(
        xlabel="forecast probability",
        ylabel="observed frequency",
        title=f"≥{threshold[:-2]} mm, day {lead_time_hours / 24:g}",
    )
    ax.legend(fontsize=8)
    figure.tight_layout()
    return figure
