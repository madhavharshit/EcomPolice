"""Classroom views of the fitted request model's inputs and study design."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score
import streamlit as st

from . import charts
from .experiment import ARTIFACT, INPUTS, REGIMES, score


FIELD_DETAILS = {
    "Value_INR": ("Item value (₹)", "The value recorded for the item when the request is submitted."),
    "Days_after_delivery": ("Days since delivery", "Elapsed time from delivery to this request."),
    "Earlier_requests": ("Earlier requests", "How many returns this shopper submitted earlier in the simulated year."),
    "Earlier_defect_claims": ("Earlier defect claims", "How many of those earlier requests gave Defective as the reason."),
    "Category": ("Item category", "The product category recorded on the order."),
    "Reason": ("Stated reason", "The reason the shopper gives for this return."),
}


def simulation_data(bundle):
    st.title("Simulation data")
    st.write("Each row is one submitted return. Explore the saved test populations used in Return evaluation.")
    population = st.selectbox("Test population", REGIMES)
    samples = bundle["samples"]
    rows = samples.loc[samples.Population.eq(population)]
    requests, shoppers, fraud = st.columns(3)
    requests.metric("Return requests", f"{len(rows):,}")
    shoppers.metric("Distinct shoppers", f"{rows.Shopper.nunique():,}")
    fraud.metric("Simulated fraud", f"{rows.Truth.mean():.1%}", help="Share of requests with Truth equal to 1.")
    views = {
        "Volume & categories": charts.volumes,
        "Values & reasons": charts.distributions,
        "Box & scatter plots": charts.relationships,
        "Correlation heatmap": charts.correlations,
    }
    view = st.radio("Explore the requests", list(views), horizontal=True)
    views[view](rows)
    with st.expander("Inspect individual test requests"):
        st.dataframe(rows[["Request", "Requested", *INPUTS, "Truth"]].head(25),
                     hide_index=True, width="stretch")
    with st.expander("Data checks for this population"):
        st.write(f"Repeated request IDs: **{rows.Request.duplicated().sum():,}**")
        st.write(f"Requests missing a model input: **{rows[INPUTS].isna().any(axis=1).sum():,}**")
        st.write(f"Requests with more earlier defect claims than earlier returns: **{rows.Earlier_defect_claims.gt(rows.Earlier_requests).sum():,}**")


@st.cache_data(show_spinner="Measuring how the fitted model uses each group of inputs…")
def permutation_drops(population, artifact_version, _rows, _entry):
    # The artifact timestamp and population identify the fixed test scores and model.
    groups = {"Category & value": ["Category", "Value_INR"], "Stated reason": ["Reason"],
              "Days since delivery": ["Days_after_delivery"],
              "Earlier requests & defects": ["Earlier_requests", "Earlier_defect_claims"]}
    original = average_precision_score(_rows.Truth, _rows.Score)
    rng = np.random.default_rng(288)
    changes = {}
    for label, columns in groups.items():
        shuffled = _rows.copy()
        drops = []
        for _ in range(5):
            order = rng.permutation(len(_rows))
            for column in columns:
                shuffled[column] = _rows[column].to_numpy()[order]
            drops.append(original - average_precision_score(_rows.Truth, score(_entry, shuffled)))
        changes[label] = np.mean(drops)
    return pd.Series(changes).sort_values()


def model_sensitivity(bundle, population, rows):
    entry = bundle["entries"][bundle["winner"]]
    drops = permutation_drops(population, ARTIFACT.stat().st_mtime_ns, rows, entry)
    fig = Figure(figsize=(8, 3.4), layout="constrained")
    ax = fig.subplots()
    ax.barh(drops.index, drops, color=charts.TEAL)
    ax.axvline(0, color=charts.GRAY, linewidth=1)
    ax.set(xlabel="Mean drop in test average precision", title="Which inputs does the fitted model rely on?")
    charts.render(fig, "Each bar averages five shuffles on this test population. A larger drop means ranking suffered more when those inputs were reassigned to other requests.")
    st.caption("Category and price move together, as do the two history counts, to preserve their relationships within each pair. Dependencies across groups can still affect the result. This diagnostic measures model reliance under the simulation.")


def features_and_labels(bundle):
    st.title("Features & labels")
    st.write("At submission, the classifier reads six fields and estimates the probability that this particular claim is fraudulent.")
    population = st.selectbox("Test population", REGIMES, key="feature_population")
    rows = bundle["samples"].loc[bundle["samples"].Population.eq(population)]
    focus = st.radio("Explore the inputs", ["Patterns in the labels", "Model reliance"], horizontal=True)
    if focus == "Model reliance":
        model_sensitivity(bundle, population, rows)
    else:
        charts.feature_signals(rows)
    threshold = bundle["entries"][bundle["winner"]]["threshold"]
    flagged = rows.Score.ge(threshold)
    fraud = rows.Truth.eq(1)
    outcomes = {"Fraud caught": flagged & fraud, "False alarm": flagged & ~fraud,
                "Missed fraud": ~flagged & fraud, "Correct clearance": ~flagged & ~fraud}
    choice = st.selectbox("Inspect a worked example", [key for key, mask in outcomes.items() if mask.any()])
    example = rows.loc[outcomes[choice]].iloc[0]
    st.subheader("What the classifier sees")
    st.caption(f"Example from the {example.Population.lower()} test population · Request {example.Request}")
    st.dataframe(pd.DataFrame([
        {"Input": FIELD_DETAILS[key][0], "Value on this request": str(example[key]),
         "Where it comes from": FIELD_DETAILS[key][1]} for key in INPUTS
    ]), hide_index=True, width="stretch")
    st.subheader("Where the answer comes from")
    st.write("The simulator draws a hidden intent for each request using the item value, a hidden shopper tendency and chance. That intent influences the stated reason and timing. The same shopper can make both legitimate and fraudulent claims.")
    truth = "fraudulent" if example.Truth else "legitimate"
    st.write(f"For this example, the simulator recorded **{truth}** as the answer. The model estimated **{example.Score:.1%}** using the inputs above. Request IDs, shopper IDs and the answer itself stay outside the classifier.")
    history = rows.loc[rows.Shopper.eq(example.Shopper) & rows.Requested.lt(example.Requested)]
    with st.expander(f"Trace the history behind this request ({len(history)} earlier returns)"):
        if history.empty:
            st.write("This is the shopper’s first request in the simulation. Both history inputs are zero.")
        else:
            st.dataframe(history[["Request", "Requested", "Reason"]].sort_values("Requested"),
                         hide_index=True, width="stretch")
            st.caption("Count these rows for earlier requests. Count those with the reason Defective for earlier defect claims.")
    st.caption("The answer key supplies training labels and lets us check predictions on fresh simulations. Confirming fraud on a real claim would require independent evidence.")


def experiment_design(bundle):
    st.title("Experiment design")
    st.write("Each stage gets a fresh population of shoppers. A shopper’s requests stay together, so their history cannot appear on both sides of a comparison.")
    st.subheader("How the model and review cutoff were chosen")
    plan = [
        ("Training", "Fit each candidate. Standardize numeric inputs and encode categories using training data."),
        ("Calibration", "Fit a logistic mapping from each model’s raw log-odds to a fraud probability."),
        ("Validation", "Select the model by average precision and its review cutoff by the highest F1."),
    ]
    st.dataframe(pd.DataFrame([
        {"Stage": stage, "Requests": size, "Purpose": purpose}
        for (stage, purpose), size in zip(plan, bundle["sizes"], strict=True)
    ]), hide_index=True, width="stretch")
    entries = bundle["entries"]
    fig, (volume, selection) = charts.panels()
    stages = [stage for stage, _ in plan]
    volume.barh(stages, bundle["sizes"], color=charts.TEAL)
    volume.invert_yaxis()
    volume.set(xlabel="Return requests", title="Independent development populations")
    names = sorted(entries, key=lambda name: entries[name]["validation_ap"])
    bars = selection.barh(names, [entries[name]["validation_ap"] for name in names], color=charts.TEAL)
    selection.bar_label(bars, fmt="%.3f", padding=3)
    selection.margins(x=.18)
    selection.set(xlabel="Average precision", title="Candidate ranking on validation")
    charts.render(fig, "The first three populations support model development. The candidates are ranked before any of the test populations are scored.")
    winner = bundle["winner"]
    st.write(f"**{winner}** ranked first. Its **{entries[winner]['threshold']:.1%}** cutoff balances precision and recall through F1. A score at or above the cutoff sends a request for review.")
    st.caption("The final forest uses 32 requests per leaf. On the same fresh simulation, average precision rose from 0.4490 with 16 to 0.4549 with 32.")
    st.subheader("What the frozen model faces next")
    st.markdown("""
- **Reference** repeats the training conditions with new shoppers.
- **Rarer fraud** lowers the probability of fraudulent intent per request.
- **Weaker signals** makes reason and timing resemble legitimate behaviour for more fraudulent claims.
""")
    st.caption("Return evaluation compares the models on these held-out populations. Your returns uses a separate simulation seed for the live demonstration.")
