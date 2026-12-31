"""Electricity Consumption Analyzer.

Run:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Electricity Consumption Analyzer", page_icon="⚡", layout="wide")

from src.app_common import sidebar_settings  # noqa: E402
from views import calculator, dashboard, estimator, household, model_info, my_bills  # noqa: E402

page = st.navigation([
    st.Page(dashboard.render, title="Dashboard", icon=":material/dashboard:", url_path="dashboard", default=True),
    st.Page(household.render, title="Household analyzer", icon=":material/home:", url_path="household"),
    st.Page(estimator.render, title="Predict & save", icon=":material/savings:", url_path="predict"),
    st.Page(my_bills.render, title="Analyze my bills", icon=":material/receipt_long:", url_path="my-bills"),
    st.Page(calculator.render, title="Bill calculator", icon=":material/calculate:", url_path="calculator"),
    st.Page(model_info.render, title="Model performance", icon=":material/monitoring:", url_path="model"),
])
sidebar_settings()
page.run()
