"""Figures drawn from the selected population of scored return requests."""
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
import streamlit as st

from .experiment import NUM

TEAL = "#176b78"
AMBER = "#b85b12"
GRAY = "#526674"
OUTCOMES = [(0, "Legitimate", TEAL), (1, "Fraudulent", AMBER)]
SHORT_NAMES = ["Value (₹)", "Days since delivery", "Earlier requests", "Earlier defects"]


def panels():
    fig = Figure(figsize=(10.5, 4.2), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    return fig, axes


def render(fig, description):
    # Render server-side so charts also work offline without a charting runtime.
    from io import BytesIO
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    buffer = BytesIO()
    FigureCanvasAgg(fig).print_png(buffer)
    st.image(buffer.getvalue(), caption=description, width="stretch")


def volumes(rows):
    fig, (monthly, category) = panels()
    grouped = rows.set_index("Requested").resample("MS").Truth.agg(["size", "sum"])
    monthly.plot(grouped.index, grouped["size"], "o-", color=TEAL, label="All requests")
    monthly.plot(grouped.index, grouped["sum"], "s-", color=AMBER, label="Simulated fraud")
    ticks = grouped.index[::2]
    monthly.set(xticks=ticks, xticklabels=ticks.strftime("%b"), ylim=(0, None),
                ylabel="Requests", title="Monthly requests")
    monthly.legend(frameon=False)
    counts = rows.Category.value_counts().sort_values()
    category.barh(counts.index, counts, color=TEAL)
    category.set(xlabel="Requests", title="Volume by item category")
    render(fig, "Monthly counts include every submitted request. The category bars show which items make up this test population.")


def distributions(rows):
    fig, (value, reasons) = panels()
    value.hist(rows.Value_INR, bins=32, color=TEAL)
    value.set(xlabel="Item value (₹)", ylabel="Requests", title="Distribution of item values")
    counts = rows.Reason.value_counts().sort_values()
    reasons.barh(counts.index, counts, color=TEAL)
    reasons.set(xlabel="Requests", title="Reasons given at submission")
    render(fig, "Each request contributes once to each chart. The catalog contains several price ranges.")


def relationships(rows):
    fig, (box, scatter) = panels()
    groups = list(rows.groupby("Category", sort=True))
    box.boxplot([group.Value_INR for _, group in groups], orientation="horizontal",
                tick_labels=[name for name, _ in groups], showfliers=True,
                flierprops={"markersize": 2, "alpha": .3}, medianprops={"color": AMBER})
    box.set(xlabel="Item value (₹)", title="Value spread within each category")
    subset = rows.sample(min(1000, len(rows)), random_state=14)
    for truth, label, color in OUTCOMES:
        group = subset.loc[subset.Truth.eq(truth)]
        scatter.scatter(group.Days_after_delivery, group.Value_INR, c=color, s=12, alpha=.45, label=label)
    scatter.set(xlabel="Days since delivery", ylabel="Item value (₹)", title="Timing and value of individual requests")
    scatter.legend(frameon=False)
    render(fig, f"Boxes cover the middle half of prices. Each dot is one of {len(subset):,} reproducibly sampled requests. Both outcomes occur across a range of values.")


def correlations(rows):
    fig = Figure(figsize=(8, 3.8), layout="constrained")
    ax = fig.subplots()
    corr = rows[NUM].corr()
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(NUM)), SHORT_NAMES, rotation=15, ha="right")
    ax.set_yticks(range(len(NUM)), SHORT_NAMES)
    for i, values in enumerate(corr.to_numpy()):
        for j, r in enumerate(values):
            ax.text(j, i, f"{r:.2f}", ha="center", va="center", color="white" if abs(r) > .6 else "black")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    render(fig, "Earlier defect claims are a subset of earlier requests. Correlation here measures linear association between numeric inputs.")


def feature_signals(rows):
    fig, (reason, timing) = panels()
    rates = rows.groupby("Reason").Truth.mean().sort_values()
    reason.barh(rates.index, rates, color=TEAL)
    reason.axvline(rows.Truth.mean(), color=AMBER, linestyle="--", label="Population fraud rate")
    reason.set(xlabel="Share labelled fraudulent", title="Simulated fraud rate by stated reason")
    reason.xaxis.set_major_formatter(PercentFormatter(1))
    reason.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, -.35))
    for truth, label, color in OUTCOMES:
        days = rows.loc[rows.Truth.eq(truth), "Days_after_delivery"]
        timing.hist(days, bins=np.arange(.5, 31.5, 2), weights=np.ones(len(days))/len(days),
                    histtype="step", linewidth=2, label=label, color=color)
    timing.set(xlabel="Days since delivery", ylabel="Share within outcome", title="Return timing by simulated outcome")
    timing.yaxis.set_major_formatter(PercentFormatter(1))
    timing.legend(frameon=False)
    render(fig, "The bars use all requests giving each reason. The timing distributions each sum to 100%. Overlap helps explain why legitimate requests can be flagged.")


def decisions(rows, m, threshold):
    fig, (matrix, scores) = panels()
    cells = np.array([[m["cleared"], m["false_alarms"]], [m["missed"], m["caught"]]])
    matrix.imshow(cells, cmap="Blues", vmin=0, aspect="auto")
    matrix.set(xticks=[0, 1], xticklabels=["Clear", "Review"], yticks=[0, 1],
               yticklabels=["Legitimate", "Fraudulent"], xlabel="Model decision",
               ylabel="Simulated outcome", title="Confusion matrix")
    for (i, j), n in np.ndenumerate(cells):
        matrix.text(j, i, f"{n:,}", ha="center", va="center", fontsize=15,
                    color="white" if n > cells.max()*.55 else "#172c36")
    for truth, label, color in OUTCOMES:
        scores.hist(rows.loc[rows.Truth.eq(truth), "Score"], bins=np.linspace(0,1,26),
                    histtype="step", linewidth=2, color=color, label=label)
    scores.axvline(threshold, color=GRAY, linestyle="--", label="Review cutoff")
    scores.set(xlabel="Estimated fraud probability", ylabel="Requests", title="Where the cutoff falls")
    scores.xaxis.set_major_formatter(PercentFormatter(1))
    scores.legend(frameon=False)
    render(fig, "Top right counts legitimate claims sent for review. Bottom left counts fraudulent claims cleared. Scores at or above the dashed cutoff enter the queue.")


def ranking(rows):
    fig, (pr, roc) = panels()
    precision, recall, _ = precision_recall_curve(rows.Truth, rows.Score)
    fpr, tpr, _ = roc_curve(rows.Truth, rows.Score)
    pr.step(recall, precision, where="post", color=TEAL)
    pr.axhline(rows.Truth.mean(), color=GRAY, linestyle="--", label="Fraud prevalence")
    pr.set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve")
    pr.legend(frameon=False)
    roc.plot(fpr, tpr, color=TEAL)
    roc.plot([0, 1], [0, 1], "--", color=GRAY, label="Random ranking")
    roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    roc.legend(frameon=False)
    for ax in (pr, roc):
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
    render(fig, "Every point corresponds to a possible cutoff. Precision–recall shows how many flagged requests are fraudulent as the model tries to catch more of them.")


def calibration(rows):
    bands = pd.cut(rows.Score, np.linspace(0, 1, 11), include_lowest=True)
    stats = rows.groupby(bands, observed=True).agg(Requests=("Truth", "size"), Estimate=("Score", "mean"), Observed=("Truth", "mean"))
    fig, (reliability, support) = panels()
    reliability.plot([0, 1], [0, 1], "--", color=GRAY, label="Perfect calibration")
    reliability.plot(stats.Estimate, stats.Observed, "o-", color=TEAL, label="Occupied bands")
    reliability.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", ylabel="Observed fraud rate", title="Probability calibration")
    reliability.legend(frameon=False)
    support.hist(rows.Score, bins=np.linspace(0, 1, 11), color=TEAL, rwidth=.9)
    support.set(xlim=(0, 1), xlabel="Predicted probability", ylabel="Requests", title="Requests behind each probability band")
    render(fig, "A point above the diagonal means the model underestimated fraud for that band. Sparse bands give less precise estimates.")
    with st.expander("Inspect probability bands"):
        stats.index = stats.index.astype(str)
        st.dataframe(stats.rename_axis("Score band").style.format({"Estimate":"{:.1%}", "Observed":"{:.1%}"}), width="stretch")
