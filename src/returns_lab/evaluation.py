"""Instructor-facing evaluation of the frozen request classifier."""
import pandas as pd
import streamlit as st

from . import charts
from .experiment import ROOT, REGIMES, measures


def comparison(bundle):
    metrics = bundle["metrics"]
    fig, (ap, recall) = charts.panels()
    for ax, column, title in [(ap, "AP", "Average precision"), (recall, "recall", "Recall at each model’s frozen cutoff")]:
        values = metrics.pivot(index="population", columns="model", values=column).reindex(REGIMES)
        values.plot.bar(ax=ax, color=[charts.GRAY, charts.AMBER, charts.TEAL], rot=0, legend=False)
        ax.set(xlabel="", ylabel=column if column == "AP" else "Recall", ylim=(0, 1.05), title=title)
    fig.legend(*ap.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    charts.render(fig, "Each group uses the same held-out requests for all three candidates. The base-rate model gives every claim the same probability.")
    table = metrics.rename(columns={"population":"Population", "model":"Candidate", "ROC_AUC":"ROC AUC"})
    st.dataframe(table[["Population", "Candidate", "AP", "ROC AUC", "Brier", "precision", "recall"]].round(3),
                 hide_index=True, width="stretch")
    lo, hi = bundle["ap_interval"]
    st.caption(f"The selected model’s reference AP has a 95% shopper-bootstrap interval of {lo:.3f}–{hi:.3f}. This measures sampling variation within the reference simulation.")


def equal_budget():
    st.subheader("Does leaf size 32 catch more fraud at the same workload?")
    st.write("Both forests rank the same 6,473 reference returns, including 836 simulated frauds. Each row gives both models the same number of review slots. The two budgets come from their original validation-selected cutoffs.")
    table = pd.read_csv(ROOT / "artifacts/evaluation/equal_budget_reference.csv")
    st.dataframe(table.style.format({"F1 · leaf 16": "{:.4f}", "F1 · leaf 32": "{:.4f}"}),
                 hide_index=True, width="stretch")
    st.write("At the original cutoffs, catches rose from **447 to 510**. Giving leaf 16 the larger queue alone raises its catch from **447 to 513**. Switching to leaf 32 at that same budget brings it to **510**.")
    st.caption("On this sample, 262 extra reviews explain the increase. The better ranking at a fixed budget changes with the queue size. Leaf 32 remains the final model based on validation average precision.")


def evidence(bundle):
    st.title("Return evaluation")
    winner = bundle["winner"]
    frozen = bundle["entries"][winner]["threshold"]
    st.write(f"**{winner}** was selected on validation data. These results use new simulated shoppers and the saved review cutoff of **{frozen:.1%}**.")
    view = st.radio("Inspect the evidence", ["Review decisions", "Ranking", "Calibration", "Compare models", "Equal review budget"], horizontal=True)
    if view == "Equal review budget":
        equal_budget()
        return
    if view == "Compare models":
        comparison(bundle)
        return
    population = st.selectbox("Inspect a test population", REGIMES)
    sample = bundle["samples"].loc[bundle["samples"].Population.eq(population)]
    threshold = frozen
    if view == "Review decisions" and st.toggle("Explore a different review cutoff"):
        threshold = st.slider("Exploratory cutoff", 0., 1., float(frozen), .01)
    m = measures(sample.Truth, sample.Score, threshold)
    st.caption(f"{len(sample):,} test requests · {int(sample.Truth.sum()):,} simulated frauds · {m['prevalence']:.1%} fraud prevalence")
    if view == "Review decisions":
        tp, fp, fn = m["caught"], m["false_alarms"], m["missed"]
        metrics = [("Precision", m["precision"]), ("Recall", m["recall"]),
                   ("F1", 2*tp/max(1,2*tp+fp+fn)), ("Accuracy", (tp+m["cleared"])/len(sample))]
        for col, (label, value) in zip(st.columns(4), metrics):
            col.metric(label, f"{value:.1%}")
        charts.decisions(sample, m, threshold)
        st.write(f"A **{threshold:.1%}** cutoff sends **{tp+fp:,}** requests to review, catches **{tp:,}** simulated frauds, and misses **{fn:,}**. **{fp:,}** legitimate requests enter review.")
        st.caption("Precision measures how often a flag is correct. Recall measures how much fraud is caught. F1 balances both. Accuracy includes legitimate clearances, which are common here.")
    elif view == "Ranking":
        ap, roc, base = st.columns(3)
        ap.metric("Average precision", f"{m['AP']:.3f}")
        roc.metric("ROC AUC", f"{m['ROC_AUC']:.3f}")
        base.metric("Base-rate average precision", f"{m['prevalence']:.3f}")
        charts.ranking(sample)
    else:
        st.metric("Brier score", f"{m['Brier']:.3f}",
                  help="Mean squared difference between each predicted probability and the 0/1 answer. Lower is better.")
        charts.calibration(sample)
    report = sample.assign(Review_cutoff=threshold, Sent_for_review=sample.Score.ge(threshold))
    st.download_button("Download scored test requests", report.to_csv(index=False),
                       f"scored_{population.lower().replace(' ', '_')}.csv", "text/csv")
