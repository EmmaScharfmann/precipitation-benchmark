"""Figures of scores against lead time."""

import pandas as pd


DEFAULT_SCORES = (
    ("probability", "ensemble_crps_mm", "CRPS (mm)"),
    ("amount", "rmse_mm", "RMSE of the mean (mm)"),
    ("exceedance", "brier_1mm", "Brier score, ≥1 mm"),
    ("occurrence", "csi_1mm", "CSI ≥1 mm"),
    ("occurrence", "frequency_bias_1mm", "Frequency bias ≥1 mm"),
    ("structure", "useful_scale_km_1mm", "Useful scale ≥1 mm (km)"),
)


def lead_time_figure(table, reference, scores=DEFAULT_SCORES):
    """One panel per score, one line per forecast, against lead time.

    Args:
        table (`pd.DataFrame`): rows of `scores.csv`.
        reference (`str`): reference to show.
        scores (`tuple`, *optional*, defaults to `DEFAULT_SCORES`): `(group, score, title)` triples.

    Returns:
        `matplotlib.figure.Figure`
    """
    import matplotlib.pyplot as plt

    rows = table[table.reference == reference]
    shown = [s for s in scores if ((rows.group == s[0]) & (rows.score == s[1])).any()]
    columns = 3
    lines = -(-len(shown) // columns)
    figure, axes = plt.subplots(lines, columns, figsize=(5 * columns, 3.4 * lines), squeeze=False)
    for ax, (group, score, title) in zip(axes.flat, shown):
        selected = rows[(rows.group == group) & (rows.score == score)]
        for forecast, values in selected.groupby("forecast"):
            values = values.sort_values("lead_time_hours")
            ax.plot(values.lead_time_hours / 24, pd.to_numeric(values.value), marker=".", label=forecast)
        ax.set(title=title, xlabel="lead time (days)")
    for ax in list(axes.flat)[len(shown) :]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    figure.suptitle(f"Against {reference}")
    figure.tight_layout()
    return figure
