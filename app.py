"""EcomPolice classroom dashboard for the return-request experiment."""
import streamlit as st

from src.returns_lab.console import PAGE_NAMES, console
from src.returns_lab.experiment import ROOT

st.set_page_config(page_title="EcomPolice | Return review", page_icon="🛍️",
                   layout="wide", initial_sidebar_state="expanded")


def open_page(page):
    st.session_state.workspace_page = page


section = st.session_state.setdefault("workspace_page", "Your returns")
if section == "Evaluation":
    section = st.session_state.workspace_page = "Return evaluation"
if section not in PAGE_NAMES:
    section = st.session_state.workspace_page = "Your returns"


def submit_search():
    st.session_state.returns_query = st.session_state.market_search.strip()
    open_page("Your returns")


st.html(ROOT / "assets" / "workspace.css")
with st.sidebar:
    st.html('<div class="ep-menu">☰ &nbsp; All departments</div>')
    for page in PAGE_NAMES:
        st.button(page, key=f"nav-{page}", width="stretch",
                  type="primary" if section == page else "tertiary",
                  on_click=open_page, args=(page,))

with st.container(key="market_header"):
    brand, search, context = st.columns([1.15, 3.6, 1], vertical_alignment="center")
    brand.html('<div class="ep-wordmark">Ecom<span>Police</span></div>')
    with search.form("catalog_search", border=False):
        field, action = st.columns([5, 1], gap=None, vertical_alignment="center")
        field.text_input("Search simulated returns", key="market_search",
                         placeholder="Search returns by product, request ID or reason", label_visibility="collapsed")
        action.form_submit_button("Search", on_click=submit_search, width="stretch")
    context.html('<div class="ep-account">Seller workspace<br><strong>Returns &amp; orders</strong></div>')
st.html(f'<div class="ep-trail">Returns center &nbsp; › &nbsp; <strong>{section}</strong></div>')
with st.container(key="market_content"):
    console(section)
