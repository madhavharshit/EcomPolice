"""Instructor-facing console for request-level simulation and inference."""
from html import escape
from base64 import b64encode
import joblib
import numpy as np
import streamlit as st
from .experiment import ROOT, ARTIFACT, CATALOG, REGIMES, score, simulate, measures

from .evaluation import evidence
from .study_pages import simulation_data, features_and_labels, experiment_design


@st.cache_resource
def load_bundle(stamp):
    return joblib.load(ARTIFACT)


@st.cache_data
def catalog_sheet():
    return b64encode((ROOT / "assets/returns-catalog.jpg").read_bytes()).decode("ascii")


def show_case(row, threshold, reveal):
    flagged = row.Score >= threshold
    label = "Review requested" if flagged else "Standard processing"
    index = next(i for i, item in enumerate(CATALOG) if item[0] == row.Category)
    position = f"{(index % 3) * 50}% {(index // 3) * 100}%"
    answer = ""
    if reveal:
        outcome = ("Correct review" if row.Truth else "False alarm") if flagged else ("Missed fraud" if row.Truth else "Correct clearance")
        truth = "Fraudulent" if row.Truth else "Legitimate"
        answer = f'<footer class="rc-answer">Simulated outcome &nbsp; <b>{truth}</b> &nbsp; · &nbsp; {outcome}</footer>'
    st.html(f"""<article class="rc-card"><header class="rc-meta">
    <span>REQUESTED<strong>{row.Requested:%d %b %Y}</strong></span>
    <span>ORDER TOTAL<strong>₹{row.Value_INR:,.2f}</strong></span>
    <span>REQUEST ID<strong>{escape(row.Request)}</strong></span></header>
    <div class="rc-body"><div class="rc-photo" role="img" aria-label="{escape(row.Product)}"
      style="background-image:url(data:image/jpeg;base64,{catalog_sheet()});background-position:{position}"></div>
    <div class="rc-item"><small>{escape(row.Category)}</small>
    <div class="rc-product">{escape(row.Product)}</div>
    <p>{escape(row.Reason)} · {row.Days_after_delivery} days after delivery</p>
    <p>{row.Earlier_requests} earlier requests · {row.Earlier_defect_claims} earlier defect claims</p></div>
    <div class="rc-decision"><strong>{row.Score:.1%}</strong><small>Model estimate</small>
    <span class="rc-tag {'review' if flagged else ''}">{label}</span></div></div>{answer}</article>""")


def live_queue(bundle):
    st.title("Your returns")
    listing, controls = st.columns([2.7, 1.15], gap="medium")
    current_seed, current_regime = st.session_state.setdefault("current_batch", (2027, "Reference"))
    with controls.container(border=True):
        st.subheader("Simulation")
        with st.form("new_batch", border=False):
            seed = st.number_input("Simulation seed", 1000, 999999, current_seed)
            regime = st.selectbox("Shopping conditions", REGIMES, index=REGIMES.index(current_regime))
            if st.form_submit_button("Generate & score requests", type="primary", width="stretch"):
                st.session_state.current_batch = (int(seed), regime)
        reveal = st.toggle("Reveal simulator’s answer key")
    seed, regime = st.session_state.current_batch
    name = bundle["winner"]
    entry = bundle["entries"][name]
    batch = simulate(seed, 180, regime)
    batch["Score"] = score(entry, batch)
    threshold = entry["threshold"]
    flagged = batch.Score >= threshold
    with controls.container(border=True):
        st.subheader("Queue summary")
        st.metric("Requests for review", f"{flagged.sum():,}")
        st.caption(f"{len(batch):,} simulated returns · {regime} · Seed {seed}")
        st.write(f"{name} · {threshold:.1%} cutoff")
        if reveal:
            stats = measures(batch.Truth, batch.Score, threshold)
            st.write(f"Caught **{stats['caught']}** · Missed **{stats['missed']}**")
            st.write(f"False alarms **{stats['false_alarms']}** · Cleared **{stats['cleared']}**")
    with listing:
        options = ["All requests", "Review requested", "Standard processing"]
        if reveal:
            options.extend(["False alarms", "Missed fraud"])
        view = st.selectbox("Queue", options)
        masks = {"Review requested": flagged, "Standard processing": ~flagged,
                 "False alarms": flagged & batch.Truth.eq(0), "Missed fraud": ~flagged & batch.Truth.eq(1)}
        visible = batch.loc[masks.get(view, np.ones(len(batch), dtype=bool))]
        query = st.session_state.get("returns_query", "")
        if query:
            st.text(f'Search results for “{query}”')
        visible = visible.loc[(visible.Request+" "+visible.Product+" "+visible.Reason).str.contains(query, case=False, regex=False)]
        visible = visible.sort_values(["Requested","Request"], ascending=False)
        if visible.empty:
            st.info("No matching requests. Try a different search or choose All requests.")
            return
        pages = (len(visible)+3)//4
        page = st.number_input(f"{len(visible):,} matching requests · Page (1–{pages})", 1, pages, 1,
                               key=f"page-{seed}-{regime}-{view}-{query}")
        for row in visible.iloc[(page-1)*4:page*4].itertuples():
            show_case(row, threshold, reveal)


def faqs():
    st.title("FAQ's")
    guide = (ROOT / "CLASSROOM.md").read_text()
    for index, section in enumerate(guide.split("#### ")[1:]):
        title, body = section.split("\n", 1)
        with st.expander(title.strip(), expanded=index == 0):
            st.markdown(body.strip())


STUDY_PAGES = {
    "Your returns": live_queue,
    "Simulation data": simulation_data,
    "Features & labels": features_and_labels,
    "Experiment design": experiment_design,
    "Return evaluation": evidence,
}
PAGE_NAMES = (*STUDY_PAGES, "FAQ's")


def console(page):
    if page == "FAQ's":
        faqs()
        return
    if not ARTIFACT.exists():
        st.title(page)
        st.info("This installation needs its first simulation run. Build the experiment to populate the dashboard with trained models and scored test requests.")
        if not st.button("Build the classroom experiment", type="primary"):
            return
        from scripts.run_request_experiment import build_experiment
        with st.spinner("Simulating shoppers, training candidates and scoring the test populations…"):
            build_experiment()
    bundle = load_bundle(ARTIFACT.stat().st_mtime_ns)
    STUDY_PAGES[page](bundle)
