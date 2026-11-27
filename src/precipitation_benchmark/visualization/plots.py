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


LOWER_IS_BETTER = ("crps", "rmse", "mae", "brier")
# Scores on a bounded 0-1 skill scale are compared in absolute terms: relative changes explode near zero.
ABSOLUTE = ("ets", "sedi", "roc_area", "fss", "csi")
SCORECARD_SCORES = (
    ("ensemble_crps_mm", "CRPS"),
    ("rmse_mm", "RMSE of the mean"),
    ("brier_1mm", "Brier ≥1 mm"),
    ("brier_10mm", "Brier ≥10 mm"),
    ("brier_20mm", "Brier ≥20 mm"),
    ("sedi_10mm", "SEDI ≥10 mm"),
    ("sedi_20mm", "SEDI ≥20 mm"),
    ("frequency_bias_20mm", "Frequency bias ≥20 mm"),
    ("fss_1mm_5cells", "FSS ≥1 mm (~140 km)"),
)


def closer_to_one(baseline_value, difference):
    """How much closer to 1 a bias is than the baseline's, for a forecast whose bias is the baseline's plus
    `difference` (positive is better)."""
    return abs(baseline_value - 1) - abs(baseline_value + difference - 1)


def improvement(score, difference, baseline_value, low, high):
    """Improvement over the baseline (positive is better) and whether it is significant.

    Errors (CRPS, RMSE, Brier) are compared in percent of the baseline; bounded skill scores (ETS, SEDI, ROC area,
    FSS) as absolute differences. A frequency bias is best at 1, so it is compared by how much closer to 1 it is;
    that is significant when it has the same sign at both ends of the paired interval of the difference.

    Returns:
        `tuple(float, bool, str)`: the improvement, its significance, and its text label.
    """
    if score.startswith("frequency_bias"):
        if not np.isfinite(baseline_value):
            return np.nan, False, ""
        value = closer_to_one(baseline_value, difference)
        ends = closer_to_one(baseline_value, low), closer_to_one(baseline_value, high)
        crosses_one = (baseline_value + low - 1) * (baseline_value + high - 1) < 0
        significant = not crosses_one and min(ends) * max(ends) > 0
        return value, significant, f"{value:+.2f}"
    significant = bool(low > 0 or high < 0)
    lower_is_better = score.startswith(LOWER_IS_BETTER) or "_crps" in score
    sign = -1 if lower_is_better else 1
    if score.startswith(ABSOLUTE):
        value = sign * difference
        return value, significant, f"{value:+.2f}"
    if not np.isfinite(baseline_value) or baseline_value == 0:
        return np.nan, False, ""
    value = sign * difference / abs(baseline_value) * 100
    return value, significant, f"{value:+.0f}%"


def scorecard_cells(rows, forecast, baseline, scores, lead_days):
    """Colours and labels of one scorecard map: white without data, grey when not significant, green or red."""
    from matplotlib.colors import to_rgb

    green, red = np.array(to_rgb("#1a9850")), np.array(to_rgb("#d73027"))
    colours, labels = np.ones((len(scores), len(lead_days), 3)), {}
    for i, (score, _) in enumerate(scores):
        for j, day in enumerate(lead_days):
            pick = rows[(rows.score == score) & (rows.lead_time_hours == day * 24)].set_index("forecast")
            if forecast not in pick.index or baseline not in pick.index:
                continue
            entry = pick.loc[forecast]
            if pd.isna(entry.get("difference_to_baseline")):
                continue
            value, significant, label = improvement(
                score,
                entry.difference_to_baseline,
                pick.loc[baseline].value,
                entry.difference_low,
                entry.difference_high,
            )
            if not np.isfinite(value):
                continue
            if not significant:
                colours[i, j] = 0.86
                continue
            scale = 0.2 if score.startswith("frequency_bias") else 0.1 if score.startswith(ABSOLUTE) else 20
            strength = min(abs(value) / scale, 1.0)
            colours[i, j] = 1 - strength * (1 - (green if value > 0 else red))
            labels[i, j] = label
    return colours, labels


def scorecard_figure(table, forecasts, references, baseline, scores=SCORECARD_SCORES, lead_days=range(1, 11)):
    """One map per forecast (rows) and reference (columns): scores against lead time, compared with the baseline.

    Green is better than the baseline, red worse, grey not significant (the paired confidence interval includes
    zero). Colour strength saturates at 20% for errors and 0.1 for skill scores; labels give the values.

    Args:
        table (`pd.DataFrame`): rows of `scores.csv`, with differences to the baseline.
        forecasts (`list(str)`): forecasts to show, one row of maps each.
        references (`list(str)`): references to show, one column of maps each.
        baseline (`str`): the forecast the differences are taken against.
        scores (`tuple`, *optional*, defaults to `SCORECARD_SCORES`): `(score, label)` pairs.
        lead_days (`iterable(int)`, *optional*): lead times shown, in days.
    """
    import matplotlib.pyplot as plt

    lead_days = list(lead_days)
    figure, axes = plt.subplots(
        len(forecasts),
        len(references),
        figsize=(0.42 * len(lead_days) * len(references) + 2.6, 0.36 * len(scores) * len(forecasts) + 1.2),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    for row, forecast in enumerate(forecasts):
        for column, reference in enumerate(references):
            ax = axes[row][column]
            rows = table[(table.reference == reference) & table.forecast.isin([forecast, baseline])]
            colours, labels = scorecard_cells(rows, forecast, baseline, scores, lead_days)
            for (i, j), label in labels.items():
                ax.text(j, i, label, ha="center", va="center", fontsize=6.5)
            ax.imshow(colours, aspect="auto")
            ax.set_xticks(range(len(lead_days)), [f"d{d}" for d in lead_days], fontsize=7)
            ax.set_yticks(range(len(scores)), [label for _, label in scores], fontsize=7)
            ax.set_xticks(np.arange(-0.5, len(lead_days)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(scores)), minor=True)
            ax.grid(which="minor", color="white", lw=1)
            ax.tick_params(which="minor", length=0)
            if row == 0:
                ax.set_title(f"vs {reference}", fontsize=10)
            if column == 0:
                ax.set_ylabel(forecast, fontsize=10, fontweight="bold")
    figure.suptitle(
        f"Compared with the baseline {baseline}: green better, red worse, grey not significant\n"
        "errors (CRPS, RMSE, Brier) in % of the baseline, skill scores (SEDI, FSS) as differences, "
        "frequency bias as how much closer to 1",
        fontsize=9,
    )
    figure.tight_layout()
    return figure


def performance_diagram(table, references, lead_time_hours=72, thresholds=("1mm", "10mm")):
    """Probability of detection against success ratio, with CSI contours and frequency-bias lines.

    A forecast that rains more moves up (more detections) and left (more false alarms) along a bias line; the diagram
    shows whether its CSI gain comes from skill or only from raining more.
    """
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(references), figsize=(4.8 * len(references), 4.6), squeeze=False)
    ratio, detection = np.meshgrid(np.linspace(0.01, 1, 200), np.linspace(0.01, 1, 200))
    csi = 1 / (1 / ratio + 1 / detection - 1)
    markers = ["o", "s", "^", "D"]
    for ax, reference in zip(axes[0], references):
        lines = ax.contour(ratio, detection, csi, levels=np.arange(0.1, 1, 0.1), colors="0.7", linewidths=0.6)
        ax.clabel(lines, fmt="%.1f", fontsize=6)
        for bias in (0.5, 0.8, 1, 1.25, 1.5, 2, 3):
            x = np.linspace(0.01, 1, 50)
            ax.plot(x, x * bias, ls="--", color="0.6", lw=0.6)
            ax.text(min(1, 1 / bias) * 0.97, min(1, bias) * 0.97, f"{bias:g}", fontsize=6, color="0.4")
        rows = table[(table.reference == reference) & (table.lead_time_hours == lead_time_hours)]
        for color, (forecast, values) in zip(plt.cm.tab10.colors, rows.groupby("forecast")):
            for marker, threshold in zip(markers, thresholds):
                pick = values.set_index("score").value
                key_d, key_s = f"probability_of_detection_{threshold}", f"success_ratio_{threshold}"
                if key_d in pick and key_s in pick:
                    ax.plot(pick[key_s], pick[key_d], marker, color=color, label=f"{forecast} ≥{threshold[:-2]} mm")
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="success ratio (1 - false alarm ratio)",
            ylabel="probability of detection",
            title=f"vs {reference}, day {lead_time_hours / 24:g}",
        )
    axes[0][0].legend(fontsize=6, loc="lower right")
    figure.tight_layout()
    return figure


def rain_characteristics_figure(table, references, lead_days=(1, 3, 5, 10)):
    """How each forecast rains compared with each reference: wet fraction, heavy-rain percentiles, frequency bias.

    Rows are references, columns are properties; the reference's own value is the black line where it exists.
    """
    import matplotlib.pyplot as plt

    properties = (
        ("wet_fraction_0.1mm", "reference_wet_fraction_0.1mm", "share of wet windows (≥0.1 mm)"),
        ("q99_mm", "reference_q99_mm", "99th percentile (mm)"),
        ("q99.9_mm", "reference_q99.9_mm", "99.9th percentile (mm)"),
        ("frequency_bias_1mm", None, "frequency bias ≥1 mm"),
        ("frequency_bias_10mm", None, "frequency bias ≥10 mm"),
    )
    figure, axes = plt.subplots(
        len(references), len(properties), figsize=(3.4 * len(properties), 2.9 * len(references)), squeeze=False
    )
    leads = [d * 24 for d in lead_days]
    for row_axes, reference in zip(axes, references):
        rows = table[(table.reference == reference) & table.lead_time_hours.isin(leads)]
        for ax, (score, observed, title) in zip(row_axes, properties):
            for forecast, values in rows[rows.score == score].groupby("forecast"):
                values = values.sort_values("lead_time_hours")
                ax.plot(values.lead_time_hours / 24, values.value.astype(float), marker=".", label=forecast)
            truth = rows[rows.score == observed].value.astype(float) if observed else pd.Series([1.0])
            if len(truth):
                ax.axhline(truth.mean(), color="k", lw=1.2)
            ax.set(title=title, xlabel="lead time (days)")
        row_axes[0].set_ylabel(reference)
    axes[0][0].legend(fontsize=7)
    figure.suptitle("How each forecast rains; black: the reference (or a perfect bias of 1)")
    figure.tight_layout()
    return figure


def score_by_reference_figure(
    table, score, references, forecasts=None, title=None, relative_to=None, daily=True, intervals=False
):
    """One score against lead time, one panel per reference, one line per forecast.

    Args:
        table (`pd.DataFrame`): rows of `scores.csv`.
        score (`str`): the score to show, e.g. `rmse_mm`.
        references (`list(str)`): references, one panel each.
        forecasts (`list(str)`, *optional*): forecasts to show; all by default.
        title (`str`, *optional*): figure title; the score name by default.
        relative_to (`str`, *optional*): show each forecast's difference to this one, in percent of its value, which
            makes small differences between close forecasts visible.
        daily (`bool`, *optional*, defaults to `True`): average the windows of each lead day, which removes the
            daily cycle of rain from short windows.
        intervals (`bool`, *optional*, defaults to `False`): shade confidence intervals (only without `daily`).
    """
    import matplotlib.pyplot as plt

    rows = table[table.score == score].copy()
    rows["value"] = rows.value.astype(float)
    if forecasts is not None:
        rows = rows[rows.forecast.isin(forecasts + ([relative_to] if relative_to else []))]
    rows["lead"] = np.ceil(rows.lead_time_hours / 24) if daily else rows.lead_time_hours / 24
    figure, axes = plt.subplots(1, len(references), figsize=(4.6 * len(references), 3.6), squeeze=False, sharey=True)
    for ax, reference in zip(axes[0], references):
        selected = rows[rows.reference == reference]
        curves = selected.groupby(["forecast", "lead"]).value.mean().unstack("forecast")
        if relative_to is not None:
            curves = (curves.div(curves[relative_to], axis=0) - 1) * 100
            ax.axhline(0, color="k", lw=0.8)
        for forecast in curves.columns:
            if relative_to is not None and forecast == relative_to:
                continue
            line = ax.plot(curves.index, curves[forecast], marker=".", label=forecast)[0]
            if intervals and not daily and relative_to is None:
                values = selected[selected.forecast == forecast].sort_values("lead")
                ax.fill_between(
                    values.lead,
                    values.low.astype(float),
                    values.high.astype(float),
                    color=line.get_color(),
                    alpha=0.12,
                )
        ax.set(title=f"vs {reference}", xlabel="lead time (days)")
    label = f"{score}, % difference to {relative_to}" if relative_to else score
    axes[0][0].set_ylabel(label)
    axes[0][0].legend(fontsize=8)
    figure.suptitle(title or label)
    figure.tight_layout()
    return figure
