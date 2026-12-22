"""
FinGuard AI - Smart Business Financial Health, Risk Detection & Decision Support System
=======================================================================================
Run with:  streamlit run app.py

Everything shown in the app (KPIs, charts, models, recommendations) is calculated from
the dataset the user uploads. No sample values, fake KPIs or hardcoded results are used.
"""

import hashlib
import html
import re
import warnings
from io import BytesIO

import numpy as np
import pandas as pd
import importlib
import streamlit as st

# Load Plotly dynamically so the app reports missing optional UI dependencies cleanly
# instead of failing during import in environments where Plotly is not installed.
PLOTLY_IMPORT_ERROR = None
try:
    px = importlib.import_module("plotly.express")
    go = importlib.import_module("plotly.graph_objects")
    pio = importlib.import_module("plotly.io")
except ImportError as error:
    PLOTLY_IMPORT_ERROR = error
    px = None
    go = None
    pio = None
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)

from sklearn.preprocessing import StandardScaler
from src.data_cleaning import build_dataset
from src.data_loader import excel_sheets, load_raw
from src.financial_metrics import (
    calculate_financial_kpis,
    revenue_series,
    customer_summary,
)
from src.anomaly_detection import run_isolation_forest
from src.customer_intelligence import compute_rfm, segment_customers
from src.revenue_prediction import (
    GRAN_CFG,
    train_and_forecast,
    get_series,
)
# =============================================================================
# CONSTANTS
# =============================================================================

APP_NAME = "FinGuard AI"
APP_VERSION = ""  # optional, e.g. "1.0"; shown in the footer when set
PAGES = [
    "Dashboard",
    "Dataset Analysis",
    "Anomaly Detection",
    "Customer Intelligence",
    "Revenue Prediction",
    "Model Evaluation",
    "Business Recommendations",
]
PALETTE = ["#4F2D7F", "#0f766e", "#d97706", "#8b6bb8", "#dc2626", "#0891b2", "#65a30d", "#be185d"]
MAX_TABLE_ROWS = 1000  # maximum rows rendered in an interactive table

# One chart style for the whole app. Set as the default so Plotly Express picks up these colours.
pio.templates["finguard"] = go.layout.Template(pio.templates["plotly_white"])
pio.templates["finguard"].layout.update(
    colorway=PALETTE, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    font=dict(family="Source Sans Pro, Source Sans 3, sans-serif", size=13, color="#4a4458"),
    title=dict(font=dict(size=15, color="#252033"), x=0.01),
)
pio.templates.default = "finguard"

NAV_ICONS = {
    "Dashboard": ":material/dashboard:",
    "Dataset Analysis": ":material/table_chart:",
    "Anomaly Detection": ":material/warning:",
    "Customer Intelligence": ":material/group:",
    "Revenue Prediction": ":material/trending_up:",
    "Model Evaluation": ":material/fact_check:",
    "Business Recommendations": ":material/lightbulb:",
}
NAV_GROUPS = {
    "Overview": ["Dashboard", "Dataset Analysis"],
    "Analysis": ["Anomaly Detection", "Customer Intelligence"],
    "Forecasting": ["Revenue Prediction", "Model Evaluation"],
    "Actions": ["Business Recommendations"],
}
# Widget keys whose values must survive page changes
KEEP_KEYS = ["dash_gran", "an_contam", "an_maxfit", "seg_k", "pred_gran", "pred_h_d", "pred_h_m",
             "excl_Daily", "excl_Monthly"]

# Column-name candidates (normalised: lower-case, letters and digits only)
CANDIDATES = {
    "date": ["invoicedate", "orderdate", "transactiondate", "date", "saledate", "purchasedate",
             "billdate", "datetime", "timestamp", "orderdatetime"],
    "customer": ["customerid", "customer", "custid", "clientid", "userid", "buyerid",
                 "customername", "clientname"],
    "invoice": ["invoiceno", "invoice", "invoiceid", "invoicenumber", "orderid", "transactionid",
                "orderno", "billno", "receiptno", "salesid"],
    "product": ["description", "productname", "product", "itemname", "item",
                "productdescription", "productcategory", "category"],
    "quantity": ["quantity", "qty", "unitssold", "unitsold", "orderquantity"],
    "price": ["unitprice", "price", "priceperunit", "sellingprice", "rate"],
    "amount": ["totalamount", "sales", "revenue", "amount", "totalsales", "salesamount",
               "totalprice", "linetotal", "total", "netsales", "grosssales"],
    "profit": ["profit", "netprofit", "grossprofit"],
}

# Forecast configuration per aggregation level
GRAN_CFG = {
    "Daily": dict(freq="D", lags=[1, 2, 7, 14], windows=[7, 14], min_len=60, good_len=180, unit="day"),
    "Monthly": dict(freq="MS", lags=[1, 2, 3], windows=[3], min_len=18, good_len=36, unit="month"),
}


# =============================================================================
# SMALL UI HELPERS (with compatibility for old and new Streamlit versions)
# =============================================================================

def money(value):
    """Format a number using the optional currency symbol typed by the user."""
    symbol = st.session_state.get("currency", "") or ""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "N/A"
    return f"{symbol}{value:,.2f}"


def show_table(df, height=None, hide_index=True):
    """Display a dataframe full-width (works on old and new Streamlit versions)."""
    kwargs = {"hide_index": hide_index}
    if height:
        kwargs["height"] = height
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except Exception:
        st.dataframe(df, use_container_width=True, **kwargs)


def show_chart(fig, height=380, money_axis=None):
    """Apply a consistent style to a Plotly figure and display it in a card."""
    fig.update_layout(
        template="finguard",
        height=height,
        margin=dict(l=12, r=12, t=52, b=12),
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title_text=""),
    )
    symbol = st.session_state.get("currency", "") or ""
    if money_axis == "x":
        fig.update_xaxes(tickprefix=symbol)
    elif money_axis == "y":
        fig.update_yaxes(tickprefix=symbol)
    with st.container(border=True):
        # theme=None stops Streamlit replacing the app's colours with its own
        try:
            st.plotly_chart(fig, theme=None, width="stretch")
        except Exception:
            st.plotly_chart(fig, theme=None, use_container_width=True)


def button(label, **kwargs):
    try:
        return st.button(label, width="stretch", **kwargs)
    except TypeError:
        return st.button(label, use_container_width=True, **kwargs)


def download_button(label, data, file_name, mime="text/csv", **kwargs):
    try:
        return st.download_button(label, data, file_name, mime, width="stretch", **kwargs)
    except TypeError:
        return st.download_button(label, data, file_name, mime, use_container_width=True, **kwargs)


def page_header(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def round_numeric(df, digits=2):
    """Round only numeric columns (dates are left untouched)."""
    out = df.copy()
    num = out.select_dtypes(include=[np.number]).columns
    out[num] = out[num].round(digits)
    return out


def arrow_safe(df):
    """Convert mixed-type object columns to strings so Streamlit can render them."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            out[col] = out[col].astype("string")
    return out


def inject_css():
    st.markdown(
        """
        <style>
        .block-container {padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1400px;}
        h1 {font-size: 1.7rem !important; padding-bottom: 0.2rem !important;}
        h2 {font-size: 1.3rem !important;}
        h3 {font-size: 1.1rem !important;}
        h1, h2, h3 {letter-spacing: -0.01em;}
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e4dfd7;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(15,23,42,0.05);
            height: 100%;
        }
        [data-testid="stMetricLabel"] {color: #6b6478;}
        [data-testid="stMetricValue"] {font-size: clamp(1.15rem, 1.9vw, 1.7rem);}
        [data-testid="stMetricValue"] * {white-space: normal !important; overflow-wrap: anywhere;}
        [data-testid="stVerticalBlockBorderWrapper"] {background: #ffffff; border-radius: 10px;}
        [data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid #e4dfd7;}
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: 0.3rem;}
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] label p {font-size: 0.82rem;}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {margin-bottom: 0;}
        .fg-brand {display: flex; align-items: center; gap: 10px; padding-bottom: 16px;
                   margin-bottom: 4px; border-bottom: 1px solid #e4dfd7;}
        .fg-footer {margin-top: 2.5rem; padding-top: 12px; border-top: 1px solid #e4dfd7;
                    text-align: center; font-size: 0.75rem; color: #6b6478;}
        .fg-logo {width: 34px; height: 34px; border-radius: 8px; background: #4F2D7F; color: #ffffff;
                  display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 0.85rem; flex-shrink: 0;}
        .fg-name {font-weight: 700; font-size: 1rem; color: #252033; line-height: 1.2;}
        .fg-tagline {font-size: 0.72rem; color: #6b6478;}
        .fg-section {font-size: 0.68rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
                     color: #8a8397; padding: 10px 0 2px 10px;}
        .fg-file {background: #F8F7F4; border: 1px solid #e4dfd7; border-radius: 8px; padding: 8px 10px;
                  font-size: 0.78rem; color: #252033; overflow-wrap: anywhere;}
        .fg-file span {color: #6b6478; font-size: 0.72rem;}
        [class*="st-key-nav_"] button {justify-content: flex-start; border: 0; background: transparent;
                                       min-height: 2.1rem; padding: 0.3rem 0.6rem; color: #4a4458;}
        [class*="st-key-nav_"] button > div {justify-content: flex-start;}
        [class*="st-key-nav_"] button:hover {background: #F1EDF7; color: #4F2D7F;}
        [class*="st-key-nav_"] button[kind="primary"] {background: #EDE7F6; color: #4F2D7F;
                                                      box-shadow: inset 3px 0 0 #4F2D7F;}
        [class*="st-key-nav_"] button[kind="primary"] p {font-weight: 600;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand():
    """Logo and product name at the top of the sidebar."""
    st.sidebar.markdown(
        f'<div class="fg-brand"><div class="fg-logo">FG</div>'
        f'<div><div class="fg-name">{APP_NAME}</div>'
        f'<div class="fg-tagline">Financial intelligence</div></div></div>',
        unsafe_allow_html=True,
    )


def render_footer():
    version = f" · Version {APP_VERSION}" if APP_VERSION else ""
    st.markdown(f'<div class="fg-footer">© 2026 {APP_NAME} · Business Financial Intelligence{version}</div>',
                unsafe_allow_html=True)


# =============================================================================
# SESSION STATE
# =============================================================================

def init_state():
    defaults = {
        "ds": None,              # processed dataset bundle
        "uploader_n": 0,         # used to reset the file uploader
        "edit_mapping": False,   # show column-mapping panel for the current dataset
        "flash": None,           # one-time message shown after a rerun
        "currency": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_results():
    """Clear every result that depends on the dataset."""
    for key in ["anomaly", "segments", "forecast", "clean_blob", "seg_k", "an_score", "an_rev"]:
        st.session_state.pop(key, None)


def keep_widget_state():
    """Streamlit forgets widget values when a page is not shown; re-assigning them keeps them."""
    for key in KEEP_KEYS:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def go_to(page):
    st.session_state["page"] = page
    st.session_state["edit_mapping"] = False


def cancel_setup():
    st.session_state["edit_mapping"] = False
    st.session_state["uploader_n"] += 1  # discards an uploaded but unprocessed file


# =============================================================================
# FILE LOADING
# =============================================================================

def norm(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def detect_columns(columns):
    """Guess which uploaded column plays which role."""
    lookup = {}
    for col in columns:
        lookup.setdefault(norm(col), col)
    found = {}
    for field, candidates in CANDIDATES.items():
        found[field] = next((lookup[c] for c in candidates if c in lookup), None)
    if found["date"] is None:
        found["date"] = next((c for c in columns if "date" in norm(c)), None)
    # If Quantity x UnitPrice is available, do not default to a total-amount column.
    if found["quantity"] and found["price"]:
        found["amount"] = None
    return found


# =============================================================================
# DATA CLEANING / STANDARDISATION
# =============================================================================

def to_num(series):
    """Convert a column to float, tolerating currency symbols and thousand separators."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype("float64")
    cleaned = series.astype("string").str.replace(r"[^\d.\-]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def to_ids(series):
    """Customer IDs as clean strings (17850.0 -> '17850')."""
    if pd.api.types.is_numeric_dtype(series):
        try:
            return series.astype("Int64").astype("string")
        except (TypeError, ValueError):
            return series.astype("string")
    return series.astype("string").str.strip()


def parse_dates(series):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(series, errors="coerce")
        non_null = int(series.notna().sum())
        if non_null and parsed.notna().sum() < 0.8 * non_null:
            try:
                parsed = pd.to_datetime(series, errors="coerce", format="mixed")
            except (TypeError, ValueError):
                pass
    return parsed





# =============================================================================
# SIDEBAR / DATASET SETUP
# =============================================================================

def process_dataset(ctx, mapping, revenue_source, remove_dups, signature):
    """Run the processing stages with a real progress bar."""
    bar = st.progress(0, text="Starting...")

    def progress(pct, text):
        bar.progress(pct, text=text)

    try:
        sales, info = build_dataset(ctx["raw"], mapping, revenue_source, remove_dups, progress)
    except Exception as error:
        bar.empty()
        st.error(f"Unable to process the dataset: {error}")
        return
    bar.progress(100, text="Done")

    reset_results()
    st.session_state["ds"] = {
        "sales": sales, "raw": ctx["raw"], "info": info, "filename": ctx["name"],
        "file_hash": ctx["hash"], "sheet": ctx["sheet"], "mapping": mapping,
        "revenue_source": revenue_source, "remove_dups": remove_dups, "key": signature,
    }
    st.session_state["edit_mapping"] = False
    st.session_state["flash"] = (
        f"Dataset processed: {info['valid_rows']:,} valid sales records ready for analysis "
        f"(from {info['n_raw']:,} uploaded rows)."
    )
    st.rerun()


def render_setup(ctx):
    """Preview, column mapping and the Process Dataset button."""
    raw = ctx["raw"]
    st.header("Dataset Setup")
    st.caption("Review the preview, confirm the detected columns, then process the dataset.")

    if st.session_state["ds"] is not None:
        st.button("Cancel and go back", on_click=cancel_setup, key="btn_cancel_setup")
    st.info(f"**{ctx['name']}** · {len(raw):,} rows · {raw.shape[1]} columns")

    st.subheader("Dataset preview")
    show_table(arrow_safe(raw.head(10)))

    st.subheader("Column mapping")
    st.caption("Columns were detected automatically from their names. Correct them if needed.")
    options = ["(none)"] + list(raw.columns)
    defaults = ctx["defaults"]
    tag = f"{ctx['hash'][:10]}_{ctx['sheet']}"

    def pick(label, field, help_text):
        default = defaults.get(field)
        index = options.index(default) if default in options else 0
        value = st.selectbox(label, options, index=index, key=f"map_{field}_{tag}", help=help_text)
        return None if value == "(none)" else value

    left, right = st.columns(2)
    with left:
        mapping = {
            "date": pick("Date column", "date", "Used for trends and forecasting."),
            "customer": pick("Customer column", "customer", "Used for customer intelligence."),
            "invoice": pick("Invoice / Order ID column", "invoice", "Used to count transactions. Invoices starting with 'C' + digits are treated as cancellations."),
            "product": pick("Product column", "product", "Used for top-product analysis."),
        }
    with right:
        mapping.update({
            "quantity": pick("Quantity column", "quantity", "Units sold."),
            "price": pick("Unit price column", "price", "Price per unit."),
            "amount": pick("Sales amount column", "amount", "Total sales value per row (optional if Quantity and Unit Price exist)."),
            "profit": pick("Profit column (optional)", "profit", "Only needed if you want profit shown. Without it the app reports sales revenue only."),
        })

    has_pair = bool(mapping["quantity"] and mapping["price"])
    has_amount = bool(mapping["amount"])
    revenue_source = "qty_price"
    if has_pair and has_amount:
        choice = st.radio("Revenue is calculated from", ["Quantity x Unit Price", "Sales amount column"],
                          horizontal=True, key=f"revsrc_{tag}")
        revenue_source = "amount" if choice == "Sales amount column" else "qty_price"
    elif has_amount and not has_pair:
        revenue_source = "amount"

    remove_dups = st.checkbox(
        "Remove exact duplicate rows", value=ctx["remove_dups"], key=f"dups_{tag}",
        help="Exact duplicate rows are excluded from analysis. Untick if repeated identical lines are legitimate in your data.",
    )

    if not (has_pair or has_amount):
        st.error("Revenue cannot be calculated yet. Map Quantity + Unit Price, or a Sales amount column.")
        return

    signature = hashlib.md5(
        f"{ctx['hash']}|{ctx['sheet']}|{sorted(mapping.items(), key=lambda kv: kv[0])}|{revenue_source}|{remove_dups}".encode()
    ).hexdigest()

    ds = st.session_state["ds"]
    if ds is not None and ds["key"] == signature:
        st.success("This dataset is already processed with these settings.")
        if button("Close mapping panel"):
            st.session_state["edit_mapping"] = False
            st.rerun()
        return

    if button("Process Dataset", type="primary"):
        process_dataset(ctx, mapping, revenue_source, remove_dups, signature)


def resolve_setup_context(uploaded, ds):
    """Decide whether the setup panel must be shown, and build its context."""
    if uploaded is not None:
        payload = uploaded.getvalue()
        file_hash = hashlib.md5(payload).hexdigest()
        sheet = None
        if uploaded.name.lower().endswith(".xlsx"):
            try:
                sheets = excel_sheets(file_hash, payload)
            except Exception as error:
                st.sidebar.error(f"Cannot read the Excel file: {error}")
                return None
            sheet = sheets[0]
            if len(sheets) > 1:
                sheet = st.sidebar.selectbox("Worksheet", sheets, key=f"sheet_{file_hash[:10]}")
        same_file = ds is not None and ds["file_hash"] == file_hash and ds["sheet"] == sheet
        if not same_file:
            try:
                with st.spinner("Reading file..."):
                    raw = load_raw(file_hash, uploaded.name, sheet, payload)
            except Exception as error:
                st.sidebar.error(f"Unable to read file: {error}")
                return None
            return {"raw": raw, "name": uploaded.name, "hash": file_hash, "sheet": sheet,
                    "defaults": detect_columns(list(raw.columns)), "remove_dups": True}

    if ds is not None and st.session_state["edit_mapping"]:
        return {"raw": ds["raw"], "name": ds["filename"], "hash": ds["file_hash"], "sheet": ds["sheet"],
                "defaults": {k: ds["mapping"].get(k) for k in CANDIDATES}, "remove_dups": ds["remove_dups"]}
    return None


# =============================================================================
# PAGE: DASHBOARD
# =============================================================================

def dashboard_alerts(ds):
    """Top risks and the status of each analysis, taken from existing results only."""
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Needs your attention")
        recs, _ = build_recommendations(ds)
        alerts = sorted((r for r in recs if r["Level"] in ("risk", "watch")), key=lambda r: LEVEL_ORDER[r["Level"]])
        if not alerts:
            st.success("No risks or watch items from the checks run so far.")
        for rec in alerts[:3]:
            with st.container(border=True):
                st.markdown(f"**{LEVEL_ICON[rec['Level']]} {rec['Title']}**")
                st.caption(rec["Evidence"])
        st.button("View all recommendations", on_click=go_to, args=("Business Recommendations",), key="dash_recs")
    with right:
        st.subheader("Analysis status")

        def card(title, page, key, summary):
            res = st.session_state.get(key)
            ready = bool(res) and res.get("key") == ds["key"]
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(summary(res) if ready else "Not run yet")
                st.button("Open" if ready else "Run analysis", on_click=go_to, args=(page,), key=f"dash_{key}")

        card("Unusual transactions", "Anomaly Detection", "anomaly",
             lambda r: f"{int(r['flags'].sum()):,} of {len(r['flags']):,} transactions flagged for review")
        card("Revenue forecast", "Revenue Prediction", "forecast",
             lambda r: f"{money(float(r['forecast_df']['Predicted Revenue'].sum()))} expected over the next "
                       f"{r['horizon']} {GRAN_CFG[r['gran']]['unit']}s")
        card("Customer groups", "Customer Intelligence", "segments",
             lambda r: f"{len(r['table']):,} customers in {r['k']} groups")


def page_dashboard(ds):
    sales = ds["sales"]
    page_header("Business Dashboard", f"Sales performance from {ds['filename']}")

    kpis = calculate_financial_kpis(sales)

    revenue = kpis["total_revenue"]
    n_tx = kpis["total_transactions"]
    n_cust = kpis["total_customers"]
    avg_tx = kpis["average_transaction"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue (Gross Sales)", money(revenue), help="Sum of valid sales values. This is revenue, not profit.")
    c2.metric("Total Transactions", f"{n_tx:,}", help="Unique invoices if an invoice column is mapped, otherwise valid rows.")
    c3.metric("Total Customers", f"{n_cust:,}" if n_cust is not None else "N/A",
              help="Unique customers. N/A if no customer column was mapped.")
    c4.metric("Average Transaction Value", money(avg_tx), help="Total revenue divided by total transactions.")

    if kpis["reported_profit"] is not None:
        p1, p2 = st.columns(2)
        p1.metric("Reported Profit (from dataset column)", money(kpis["reported_profit"]))
        p2.metric("Profit Margin",
                  f"{kpis['profit_margin']:.1f}%" if kpis["profit_margin"] is not None else "N/A")
        st.caption("Profit is taken directly from the profit column you mapped; it is not estimated.")
    else:
        st.caption("Revenue shown above is gross sales. Net profit is not calculated because the dataset has no cost or profit information.")

    # ---- Revenue trend ----
    st.subheader("Revenue Trend")
    if "Date" not in sales.columns or sales["Date"].notna().sum() == 0:
        st.info("No usable date column was found, so the revenue trend cannot be shown.")
    else:
        gran = st.radio("View", ["Daily", "Monthly"], horizontal=True, key="dash_gran")
        series = revenue_series(sales, ds["key"], gran)
        if len(series) < 2:
            st.info("Not enough dated records to draw a trend.")
        else:
            fmt = "%d %b %Y" if gran == "Daily" else "%b %Y"
            fig = px.line(x=series.index, y=series.values, markers=(gran == "Monthly"),
                          labels={"x": "Date", "y": "Revenue"},
                          title=f"Revenue peaked {'on' if gran == 'Daily' else 'in'} {series.idxmax():{fmt}} at {money(float(series.max()))}")
            show_chart(fig, money_axis="y")
            st.caption(f"The latest {'day' if gran == 'Daily' else 'month'} may be incomplete.")

    dashboard_alerts(ds)

    left, right = st.columns(2)

    # ---- Top products ----
    with left:
        st.subheader("Top-Selling Products")
        if "Product" not in sales.columns:
            st.info("No product column was mapped.")
        else:
            tab_rev, tab_qty = st.tabs(["By revenue", "By quantity"])
            with tab_rev:
                top = sales.groupby("Product", observed=True)["Revenue"].sum().nlargest(10).sort_values()
                share = top.sum() / sales["Revenue"].sum() * 100
                fig = px.bar(x=top.values, y=top.index.astype(str), orientation="h",
                             labels={"x": "Revenue", "y": ""},
                             title=f"Top {len(top)} products bring {share:.0f}% of revenue")
                show_chart(fig, 400, money_axis="x")
            with tab_qty:
                if "Quantity" in sales.columns:
                    top = sales.groupby("Product", observed=True)["Quantity"].sum().nlargest(10).sort_values()
                    fig = px.bar(x=top.values, y=top.index.astype(str), orientation="h",
                                 labels={"x": "Units sold", "y": ""}, title=f"{top.index[-1]} sells the most units")
                    show_chart(fig, 400)
                else:
                    st.info("No quantity column was mapped.")

    # ---- Customer overview ----
    with right:
        st.subheader("Customer Purchasing Overview")
        if "Customer" not in sales.columns:
            st.info("No customer column was mapped.")
        else:
            cust = customer_summary(sales, ds["key"])
            if cust.empty:
                st.info("No customer records with valid sales were found.")
            else:
                repeat = float((cust["Orders"] >= 2).mean() * 100)
                k1, k2, k3 = st.columns(3)
                k1.metric("Revenue / Customer", money(cust["Revenue"].mean()))
                k2.metric("Orders / Customer", f"{cust['Orders'].mean():.1f}")
                k3.metric("Repeat Rate", f"{repeat:.1f}%", help="Customers with 2 or more orders.")
                top = cust.nlargest(10, "Revenue").sort_values("Revenue")
                share = top["Revenue"].sum() / cust["Revenue"].sum() * 100
                fig = px.bar(top, x="Revenue", y="Customer", orientation="h",
                             title=f"Top {len(top)} customers bring {share:.0f}% of customer revenue")
                fig.update_yaxes(type="category", title_text="")
                show_chart(fig, 300, money_axis="x")


# =============================================================================
# PAGE: DATASET ANALYSIS
# =============================================================================

def page_dataset_analysis(ds):
    raw, info, sales = ds["raw"], ds["info"], ds["sales"]
    page_header("Dataset Analysis", "Structure, quality and cleaning summary of the uploaded dataset.")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Rows", f"{info['n_raw']:,}")
    c2.metric("Total Columns", f"{info['n_cols']}")
    c3.metric("Missing Values", f"{info['missing_cells']:,}")
    c4.metric("Duplicate Records", f"{info['dup_rows']:,}")
    c5.metric("Valid Sales Records", f"{info['valid_rows']:,}", help="Rows used by every analysis page.")

    tabs = st.tabs(["Overview & Preview", "Data Types & Missing", "Numerical Summary", "Data Quality Report", "Download"])

    with tabs[0]:
        details = pd.DataFrame({
            "Item": ["Filename", "Upload status", "Rows", "Columns", "Revenue calculated from", "Date range"],
            "Value": [
                ds["filename"], "Processed", f"{info['n_raw']:,}", str(info["n_cols"]), info["revenue_source"],
                f"{info['date_min']:%Y-%m-%d} to {info['date_max']:%Y-%m-%d}"
                if info["date_min"] is not None and pd.notna(info["date_min"]) else "Not available",
            ],
        })
        show_table(details)
        st.subheader("Detected column roles")
        roles = pd.DataFrame({
            "Role": ["Date", "Customer", "Invoice / Order ID", "Product", "Quantity", "Unit price", "Sales amount", "Profit"],
            "Column": [ds["mapping"].get(k) or "Not mapped" for k in
                       ["date", "customer", "invoice", "product", "quantity", "price", "amount", "profit"]],
        })
        show_table(roles)
        st.caption("Use 'Change column mapping' in the sidebar to correct these.")
        st.subheader("Dataset preview")
        n = st.slider("Rows to preview", 5, 100, 20, key="preview_rows")
        show_table(arrow_safe(raw.head(n)))

    with tabs[1]:
        st.subheader("Column data types and missing values")
        show_table(info["profile"])
        miss = info["profile"][info["profile"]["Missing"] > 0].sort_values("Missing %")
        if miss.empty:
            st.success("No missing values were found.")
        else:
            fig = px.bar(miss, x="Missing %", y="Column", orientation="h", title="Missing values by column (%)")
            show_chart(fig, max(300, 40 * len(miss) + 100))

    with tabs[2]:
        if info["numeric_summary"].empty:
            st.info("The dataset has no numeric columns to summarise.")
        else:
            st.subheader("Numerical summary")
            show_table(round_numeric(info["numeric_summary"], 3))

    with tabs[3]:
        st.subheader("Data quality report")
        total = max(info["n_raw"], 1)

        def row(check, count, treatment):
            status = "OK" if count == 0 else "Review"
            return {"Check": check, "Records": f"{count:,}", "% of rows": f"{count / total * 100:.2f}%",
                    "Status": status, "Treatment": treatment}

        rows = [
            row("Exact duplicate rows", info["dup_rows"],
                "Excluded from analysis" if info["removed_dups"] else "Kept (duplicate removal was switched off)"),
            row("Missing / non-numeric sales value", info["revenue_missing"], "Excluded from analysis"),
            row("Zero or negative sales value", info["revenue_nonpositive"], "Excluded from analysis (refunds / adjustments)"),
            row("Quantity zero or negative", info["nonpositive_qty"], "Excluded from analysis (returns)"),
            row("Cancelled invoices (start with 'C' + digits)", info["cancelled"], "Excluded from analysis"),
        ]
        if info["missing_date"] is not None:
            rows.append(row("Valid records with missing / invalid date", info["missing_date"],
                            "Kept for totals; excluded from time-based analysis"))
        if info["missing_customer"] is not None:
            rows.append(row("Valid records with missing customer", info["missing_customer"],
                            "Kept for totals; excluded from customer analysis"))
        show_table(pd.DataFrame(rows))
        st.info(f"{info['valid_rows']:,} of {info['n_raw']:,} rows ({info['valid_rows'] / total * 100:.1f}%) "
                "are used for analysis. A row can fail more than one check, so the counts above may overlap.")

    with tabs[4]:
        st.subheader("Download cleaned dataset")
        choice = st.radio(
            "Version",
            ["Analysis-ready sales records (standardised columns)", "Original columns with duplicates removed"],
            key="clean_choice",
        )
        if button("Prepare download", key="prep_clean"):
            with st.spinner("Preparing file..."):
                frame = sales if choice.startswith("Analysis") else raw.drop_duplicates()
                st.session_state["clean_blob"] = {
                    "choice": choice, "key": ds["key"],
                    "bytes": frame.to_csv(index=False).encode("utf-8"),
                }
        blob = st.session_state.get("clean_blob")
        if blob and blob["key"] == ds["key"] and blob["choice"] == choice:
            download_button("Download cleaned dataset (CSV)", blob["bytes"], "finguard_cleaned_dataset.csv")
        else:
            st.caption("Click 'Prepare download' first. This keeps large datasets fast.")


# =============================================================================
# PAGE: ANOMALY DETECTION
# =============================================================================

def explain_unusual(unusual, sales):
    """Plain-language hint on which value(s) are extreme (top 1% of the dataset)."""
    reason = pd.Series("", index=unusual.index)
    for col, label in [("Revenue", "very high value"), ("Quantity", "very high quantity"),
                       ("UnitPrice", "very high unit price")]:
        if col in sales.columns:
            threshold = sales[col].quantile(0.99)
            reason = reason + pd.Series(np.where(unusual[col] > threshold, label + "; ", ""), index=unusual.index)
    reason = reason.str.rstrip("; ")
    return reason.replace("", "Unusual combination of values")


def page_anomaly(ds):
    sales = ds["sales"]
    page_header("Anomaly Detection", "Isolation Forest highlights transactions that differ from the usual pattern.")

    if len(sales) < 50:
        st.warning("At least 50 valid transactions are needed for reliable anomaly detection.")
        return

    st.info("An unusual transaction is only a statistical outlier. It is **not** confirmed fraud and should be "
            "checked against the original invoice.")

    c1, c2 = st.columns(2)
    st.session_state.setdefault("an_contam", 2.0)
    st.session_state.setdefault("an_maxfit", 50_000)
    contamination = c1.slider(
        "Expected share of unusual transactions (%)", 0.5, 10.0, step=0.5, key="an_contam",
        help="Higher values flag more transactions as unusual.") / 100
    max_fit = c2.select_slider(
        "Maximum records used to train the model", options=[10_000, 25_000, 50_000, 100_000], key="an_maxfit",
        help="Large datasets are sampled for training to keep the app fast. Every transaction is still scored.")
    n = len(sales)
    if n > max_fit:
        st.caption(f"The dataset has {n:,} valid transactions. The model is trained on a random sample of "
                   f"{max_fit:,}; all {n:,} transactions are then scored.")
    else:
        st.caption(f"All {n:,} valid transactions are used to train and score the model.")

    if button("Run Anomaly Detection", type="primary"):
        with st.spinner("Training Isolation Forest and scoring transactions..."):
            scores, flags, n_fit, features = run_isolation_forest(sales, ds["key"], contamination, max_fit)
        st.session_state["anomaly"] = {"key": ds["key"], "scores": scores, "flags": flags, "n_fit": n_fit,
                                       "contamination": contamination, "features": features, "max_fit": max_fit}

    res = st.session_state.get("anomaly")
    if not res or res["key"] != ds["key"]:
        st.info("Set the options above and click **Run Anomaly Detection**.")
        return

    if res["contamination"] != contamination or res.get("max_fit", max_fit) != max_fit:
        st.warning(f"These results were produced with {res['contamination'] * 100:.1f}% expected unusual transactions "
                   f"and up to {res.get('max_fit', max_fit):,} training records. Click **Run Anomaly Detection** to update them.")
    flags, scores = res["flags"], res["scores"]
    n_unusual = int(flags.sum())
    unusual = sales.loc[flags].copy()
    unusual["Anomaly Score"] = scores[flags]
    unusual["Possible Reason"] = explain_unusual(unusual, sales)
    rev_share = unusual["Revenue"].sum() / sales["Revenue"].sum() * 100

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Transactions Analysed", f"{n:,}")
    k2.metric("Normal", f"{n - n_unusual:,}")
    k3.metric("Unusual", f"{n_unusual:,}")
    k4.metric("Unusual %", f"{n_unusual / n * 100:.2f}%")
    k5.metric("Revenue in Unusual", f"{rev_share:.1f}%", help="Share of total revenue carried by unusual transactions.")
    st.caption(f"Model features: {', '.join(res['features'])} (log-scaled). Trained on {res['n_fit']:,} records. "
               "Anomaly score: higher = more unusual.")

    # ---- Visualisation (sampled for speed) ----
    plot = pd.DataFrame({"Revenue": sales["Revenue"].to_numpy(), "Score": scores,
                         "Status": np.where(flags, "Unusual", "Normal")})
    if "Quantity" in sales.columns:
        plot["Quantity"] = sales["Quantity"].to_numpy()
    normal_part = plot[plot["Status"] == "Normal"]
    unusual_part = plot[plot["Status"] == "Unusual"]
    plot = pd.concat([
        normal_part.sample(min(4000, len(normal_part)), random_state=1),
        unusual_part.sample(min(4000, len(unusual_part)), random_state=1),
    ])
    left, right = st.columns(2)
    with left:
        if "Quantity" in plot.columns:
            fig = px.scatter(plot, x="Quantity", y="Revenue", color="Status", log_x=True, log_y=True, opacity=0.6,
                             color_discrete_map={"Normal": "#4F2D7F", "Unusual": "#dc2626"},
                             title="Quantity vs revenue (sampled points)")
        else:
            fig = px.strip(plot, x="Status", y="Revenue", color="Status", log_y=True,
                           color_discrete_map={"Normal": "#4F2D7F", "Unusual": "#dc2626"},
                           title="Revenue by status (sampled points)")
        show_chart(fig)
    with right:
        fig = px.histogram(plot, x="Score", color="Status", nbins=50, barmode="overlay", opacity=0.7,
                           color_discrete_map={"Normal": "#4F2D7F", "Unusual": "#dc2626"},
                           title="Anomaly score distribution (sampled)")
        show_chart(fig)

    # ---- Filterable table ----
    st.subheader("Unusual transactions")
    if unusual.empty:
        st.success("No transactions were flagged with the current settings.")
        return
    f1, f2, f3, f4 = st.columns(4)
    score_lo, score_hi = float(unusual["Anomaly Score"].min()), float(unusual["Anomaly Score"].max())
    if score_lo < score_hi:
        min_score = f1.slider("Minimum anomaly score", score_lo, score_hi, score_lo, key="an_score")
    else:
        min_score = score_lo
        f1.caption(f"Anomaly score: {score_lo:.3f}")
    rev_lo, rev_hi = float(unusual["Revenue"].min()), float(unusual["Revenue"].max())
    if rev_lo < rev_hi:
        rev_range = f2.slider("Revenue range", rev_lo, rev_hi, (rev_lo, rev_hi), key="an_rev")
    else:
        rev_range = (rev_lo, rev_hi)
    product_text = f3.text_input("Product contains", key="an_prod") if "Product" in unusual.columns else ""
    customer_text = f4.text_input("Customer contains", key="an_cust") if "Customer" in unusual.columns else ""

    view = unusual[(unusual["Anomaly Score"] >= min_score) &
                   (unusual["Revenue"] >= rev_range[0]) & (unusual["Revenue"] <= rev_range[1])]
    if product_text:
        view = view[view["Product"].astype(str).str.contains(product_text, case=False, na=False, regex=False)]
    if customer_text:
        view = view[view["Customer"].astype(str).str.contains(customer_text, case=False, na=False, regex=False)]
    view = view.sort_values("Anomaly Score", ascending=False)

    show_cols = [c for c in ["Date", "Invoice", "Customer", "Product", "Quantity", "UnitPrice", "Revenue"]
                 if c in view.columns] + ["Anomaly Score", "Possible Reason"]
    st.caption(f"{len(view):,} transactions match the filters"
               + (f" (showing the first {MAX_TABLE_ROWS:,}; the download contains all)." if len(view) > MAX_TABLE_ROWS else "."))
    show_table(arrow_safe(view[show_cols].head(MAX_TABLE_ROWS)), height=380)
    download_button("Download unusual transactions (CSV)", view[show_cols].to_csv(index=False).encode("utf-8"),
                    "unusual_transactions.csv")


# =============================================================================
# PAGE: CUSTOMER INTELLIGENCE
# =============================================================================

def page_customers(ds):
    sales = ds["sales"]
    page_header("Customer Intelligence", "RFM analysis and K-Means customer segmentation.")

    if "Customer" not in sales.columns or "Date" not in sales.columns:
        st.warning("Customer segmentation needs both a **customer** column and a **date** column. "
                   "Use 'Change column mapping' in the sidebar if they exist under different names.")
        return

    rfm = compute_rfm(sales, ds["key"])
    if len(rfm) < 10:
        st.warning(f"Only {len(rfm)} customers with valid dated purchases were found. At least 10 are needed for segmentation.")
        return

    max_k = int(min(6, len(rfm) - 1))
    st.session_state.setdefault("seg_k", min(4, max_k))
    k = st.slider("Number of customer groups", 2, max_k, key="seg_k",
                  help="K-Means will split customers into this many groups based on Recency, Frequency and Monetary value.")
    with st.spinner("Segmenting customers..."):
        seg, silhouette, tier_names = segment_customers(rfm, k)

    st.session_state["segments"] = {"key": ds["key"], "table": seg, "k": k}

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers Analysed", f"{len(seg):,}")
    k2.metric("Avg Recency (days)", f"{seg['Recency'].mean():.0f}", help="Days since the last purchase (lower is better).")
    k3.metric("Avg Frequency", f"{seg['Frequency'].mean():.1f}", help="Number of orders per customer.")
    k4.metric("Avg Monetary Value", money(seg["Monetary"].mean()), help="Total spend per customer.")
    if np.isfinite(silhouette):
        st.caption(f"Cluster separation (silhouette score): {silhouette:.2f}. Values closer to 1 mean clearer groups; "
                   "values near 0 mean groups overlap.")

    summary = seg.groupby("Segment").agg(
        Customers=("Monetary", "size"), Avg_Recency=("Recency", "mean"), Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"), Total_Revenue=("Monetary", "sum"),
    ).reindex(tier_names)
    summary["Revenue Share %"] = summary["Total_Revenue"] / summary["Total_Revenue"].sum() * 100
    summary = summary.round(2).reset_index()

    tab1, tab2, tab3 = st.tabs(["Segments", "Purchasing behaviour", "Customer table"])

    with tab1:
        left, right = st.columns(2)
        with left:
            fig = px.bar(summary, x="Segment", y="Customers", color="Segment", title="Customers per group",
                         category_orders={"Segment": tier_names})
            fig.update_layout(showlegend=False)
            show_chart(fig)
        with right:
            fig = px.bar(summary, x="Segment", y="Total_Revenue", color="Segment", title="Revenue contributed by each group",
                         category_orders={"Segment": tier_names}, labels={"Total_Revenue": "Revenue"})
            fig.update_layout(showlegend=False)
            show_chart(fig, money_axis="y")
        st.subheader("RFM summary by group")
        show_table(summary)
        st.caption("Groups are ranked automatically by their average Recency, Frequency and Monetary values "
                   "(Tier 1 = strongest). Their business meaning should be read from the averages above.")

    with tab2:
        sample = seg.sample(min(5000, len(seg)), random_state=1).reset_index()
        left, right = st.columns(2)
        with left:
            fig = px.scatter(sample, x="Frequency", y="Monetary", color="Segment", log_x=True, log_y=True, opacity=0.6,
                             category_orders={"Segment": tier_names}, title="Frequency vs spend (sampled customers)")
            show_chart(fig)
        with right:
            fig = px.scatter(sample, x="Recency", y="Monetary", color="Segment", log_y=True, opacity=0.6,
                             category_orders={"Segment": tier_names}, title="Recency vs spend (sampled customers)")
            show_chart(fig)
        left, right = st.columns(2)
        with left:
            fig = px.histogram(seg, x="Monetary", nbins=50, log_y=True, title="Distribution of customer spend")
            show_chart(fig)
        with right:
            fig = px.histogram(seg, x="Frequency", nbins=40, log_y=True, title="Distribution of order counts")
            show_chart(fig)

    with tab3:
        choice = st.multiselect("Filter by group", tier_names, default=tier_names)
        table = seg[seg["Segment"].isin(choice)].sort_values("Monetary", ascending=False)
        st.caption(f"{len(table):,} customers"
                   + (f" (showing the top {MAX_TABLE_ROWS:,} by spend; the download contains all)." if len(table) > MAX_TABLE_ROWS else "."))
        show_table(table.head(MAX_TABLE_ROWS).reset_index(), height=420)
        download_button("Download customer segmentation (CSV)", table.reset_index().to_csv(index=False).encode("utf-8"),
                        "customer_segmentation.csv")


# =============================================================================
# PAGE: REVENUE PREDICTION
# =============================================================================

def show_forecast_results(bundle):
    gran = bundle["gran"]
    unit = GRAN_CFG[gran]["unit"]
    forecast_df, test_df, history = bundle["forecast_df"], bundle["test_df"], bundle["history"]
    m = bundle["metrics"]

    st.divider()
    st.subheader("Forecast results")
    for text in bundle["warnings"]:
        st.warning(text)

    recent = float(history.iloc[-bundle["horizon"]:].sum()) if len(history) >= bundle["horizon"] else None
    total = float(forecast_df["Predicted Revenue"].sum())
    change = (total - recent) / recent * 100 if recent and recent > 0 else None

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Forecast Revenue ({bundle['horizon']} {unit}s)", money(total))
    k2.metric(f"Avg per {unit}", money(total / bundle["horizon"]))
    k3.metric(f"vs previous {bundle['horizon']} {unit}s", f"{change:+.1f}%" if change is not None else "N/A",
              help="Forecast total compared with the same number of most recent observed periods.")
    k4.metric("Test MAE", money(m["MAE"]), help="Average absolute error on the held-out test period.")

    tail = history.iloc[-min(len(history), 120 if gran == "Daily" else 36):]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tail.index, y=tail.values, name="Historical revenue", line=dict(color=PALETTE[0])))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Indicative Upper"], line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Indicative Lower"], fill="tonexty",
                             fillcolor="rgba(217,119,6,0.18)", line=dict(width=0), name="Indicative range (± test RMSE)"))
    fig.add_trace(go.Scatter(x=forecast_df["Date"], y=forecast_df["Predicted Revenue"], name="Forecast",
                             line=dict(color=PALETTE[2], dash="dash")))
    headline = "Forecast for the coming periods"
    if change is not None:
        headline = f"Forecast is {abs(change):.1f}% {'above' if change >= 0 else 'below'} the previous {bundle['horizon']} {unit}s"
    fig.update_layout(title=headline, xaxis_title="Date", yaxis_title="Revenue")
    show_chart(fig, 420, money_axis="y")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=test_df["Date"], y=test_df["Actual Revenue"], name="Actual", line=dict(color=PALETTE[0])))
    fig.add_trace(go.Scatter(x=test_df["Date"], y=test_df["Predicted Revenue"], name="Predicted", line=dict(color=PALETTE[2])))
    fig.update_layout(title="Actual vs predicted revenue (held-out test period)", xaxis_title="Date", yaxis_title="Revenue")
    with st.expander("How close was the model on past data?"):
        show_chart(fig, 380, money_axis="y")

    st.subheader("Forecast table")
    show_table(round_numeric(forecast_df))
    c1, c2 = st.columns(2)
    with c1:
        download_button("Download forecast (CSV)", forecast_df.to_csv(index=False).encode("utf-8"), "revenue_forecast.csv")
    with c2:
        download_button("Download trained model (.joblib)", bundle["model_bytes"], "revenue_model.joblib",
                        "application/octet-stream")
    st.caption("This model forecasts sales revenue, not profit. The indicative range is simply the forecast ± the test RMSE; "
               "it is not a statistical confidence interval. Multi-step forecasts feed earlier predictions back in as inputs, "
               "so accuracy typically falls the further ahead you forecast.")


def page_prediction(ds):
    page_header("Revenue Prediction", "Random Forest forecast built from lag features, rolling averages and calendar features.")
    sales = ds["sales"]
    if "Date" not in sales.columns or sales["Date"].notna().sum() == 0:
        st.warning("Revenue prediction needs a usable **date** column. Use 'Change column mapping' in the sidebar.")
        return

    c1, c2, c3 = st.columns(3)
    gran = c1.radio("Aggregation level", ["Daily", "Monthly"], horizontal=True, key="pred_gran",
                    help="Monthly needs at least 18 months of data; Daily needs at least 60 days.")
    if gran == "Daily":
        st.session_state.setdefault("pred_h_d", 14)
        horizon = c2.select_slider("Forecast horizon (days)", options=[7, 14, 30, 60, 90], key="pred_h_d")
    else:
        st.session_state.setdefault("pred_h_m", 3)
        horizon = c2.slider("Forecast horizon (months)", 1, 12, key="pred_h_m")
    st.session_state.setdefault(f"excl_{gran}", gran == "Monthly")
    exclude_last = c3.checkbox("Exclude last period (may be incomplete)", key=f"excl_{gran}",
                               help="The final day/month in a dataset is often partial and would bias the model.")

    series = get_series(ds, gran, exclude_last)
    cfg = GRAN_CFG[gran]
    if len(series) < cfg["min_len"]:
        st.error(f"Only {len(series)} {cfg['unit']}s of history are available, but at least {cfg['min_len']} are required "
                 f"for {gran.lower()} forecasting. Try the other aggregation level or upload a longer history.")
        if len(series):
            fig = px.line(x=series.index, y=series.values, labels={"x": "Date", "y": "Revenue"},
                          title=f"{gran} revenue (history available)")
            show_chart(fig)
        return

    fig = px.line(x=series.index, y=series.values, labels={"x": "Date", "y": "Revenue"}, title=f"Historical {gran.lower()} revenue")
    show_chart(fig, 320)
    st.caption(f"{len(series)} {cfg['unit']}s of history ({series.index.min():%Y-%m-%d} to {series.index.max():%Y-%m-%d}). "
               f"The last 20% (in time order) is held out for testing. {cfg['unit'].capitalize()}s without sales count as zero revenue.")

    if button("Generate Revenue Forecast", type="primary"):
        try:
            with st.spinner("Training Random Forest and generating forecast..."):
                bundle = train_and_forecast(series, gran, int(horizon))
            bundle["key"] = ds["key"]
            bundle["exclude_last"] = exclude_last
            st.session_state["forecast"] = bundle
        except Exception as error:
            st.error(f"Forecast could not be generated: {error}")
            return

    bundle = st.session_state.get("forecast")
    if bundle and bundle.get("key") == ds["key"]:
        shown = (bundle["gran"], bundle["horizon"], bundle.get("exclude_last", exclude_last))
        if shown != (gran, int(horizon), exclude_last):
            st.warning(f"The results below are the earlier {bundle['gran'].lower()} forecast for {bundle['horizon']} "
                       f"{GRAN_CFG[bundle['gran']]['unit']}s. Click **Generate Revenue Forecast** to apply your new settings.")
        show_forecast_results(bundle)
    else:
        st.info("Choose the settings above and click **Generate Revenue Forecast**.")


# =============================================================================
# PAGE: MODEL EVALUATION
# =============================================================================

def run_default_forecast(ds):
    """Used when the evaluation page is opened before a forecast was generated."""
    for gran, horizon, excl in [("Daily", 14, False), ("Monthly", 3, True)]:
        series = get_series(ds, gran, excl)
        if len(series) >= GRAN_CFG[gran]["min_len"]:
            bundle = train_and_forecast(series, gran, horizon)
            bundle["key"] = ds["key"]
            bundle["exclude_last"] = excl
            return bundle
    return None


def page_evaluation(ds):
    page_header("Model Evaluation", "Held-out test results for the revenue prediction model.")
    sales = ds["sales"]
    if "Date" not in sales.columns or sales["Date"].notna().sum() == 0:
        st.warning("Model evaluation needs a usable **date** column.")
        return

    bundle = st.session_state.get("forecast")
    if not bundle or bundle.get("key") != ds["key"]:
        st.info("No forecast model has been trained yet. Generate one on the **Revenue Prediction** page, "
                "or evaluate with default settings (daily data if at least 60 days exist, otherwise monthly).")
        if button("Run evaluation with default settings", type="primary"):
            try:
                with st.spinner("Training and evaluating model..."):
                    bundle = run_default_forecast(ds)
            except Exception as error:
                st.error(f"Evaluation failed: {error}")
                return
            if bundle is None:
                st.error("The dataset has too little history for evaluation (needs 60+ days or 18+ months).")
                return
            st.session_state["forecast"] = bundle
            st.rerun()
        return

    m, test_df = bundle["metrics"], bundle["test_df"]
    unit = GRAN_CFG[bundle["gran"]]["unit"]
    for text in bundle["warnings"]:
        st.warning(text)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("MAE", money(m["MAE"]), help="Mean Absolute Error: the average size of the prediction error, in revenue units.")
    k2.metric("RMSE", money(m["RMSE"]), help="Root Mean Squared Error: like MAE but penalises large errors more.")
    k3.metric("R² Score", f"{m['R2']:.3f}" if m["R2"] is not None else "N/A",
              help="1.0 = perfect, 0 = no better than predicting the average, negative = worse than the average.")
    k4.metric("Naive baseline MAE", money(m["Baseline MAE"]), help="Error if you simply predicted 'same as the previous period'.")

    st.caption(f"Train: {bundle['train_start']:%Y-%m-%d} to {bundle['train_end']:%Y-%m-%d} ({bundle['n_train']} {unit}s). "
               f"Test: {bundle['test_start']:%Y-%m-%d} to {bundle['test_end']:%Y-%m-%d} ({bundle['n_test']} {unit}s). "
               "Split is chronological; no random shuffling.")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=test_df["Date"], y=test_df["Actual Revenue"], name="Actual", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=test_df["Date"], y=test_df["Predicted Revenue"], name="Predicted", mode="lines+markers"))
    fig.update_layout(title="Actual vs predicted revenue (test set)", xaxis_title="Date", yaxis_title="Revenue")
    show_chart(fig, 400, money_axis="y")

    left, right = st.columns(2)
    with left:
        fig = px.bar(test_df, x="Date", y="Prediction Error", title="Prediction error over time (actual − predicted)")
        show_chart(fig, 320)
    with right:
        fig = px.bar(bundle["importance"].head(10).sort_values("Importance"), x="Importance", y="Feature",
                     orientation="h", title="Feature importance")
        show_chart(fig, 320)

    # ---- Written performance summary built from the actual numbers ----
    st.subheader("Model performance summary")
    mean_actual = m["Mean Actual (Test)"]
    lines = []
    if mean_actual > 0:
        lines.append(f"- On average the predictions are off by **{money(m['MAE'])}** per {unit}, "
                     f"about **{m['MAE'] / mean_actual * 100:.1f}%** of the average actual revenue in the test period.")
    if m["R2"] is None:
        lines.append("- R² could not be calculated (the test set is too small or has no variation).")
    elif m["R2"] < 0:
        lines.append(f"- R² is **{m['R2']:.2f}**: the model explains the test data worse than simply using the average.")
    else:
        lines.append(f"- R² is **{m['R2']:.2f}**: the model explains about {m['R2'] * 100:.0f}% of the variation in test revenue.")
    if m["MAE"] < m["Baseline MAE"]:
        gain = (1 - m["MAE"] / m["Baseline MAE"]) * 100 if m["Baseline MAE"] > 0 else 0
        lines.append(f"- The model beats the naive 'same as previous {unit}' baseline, with an MAE **{gain:.1f}% lower**.")
    else:
        lines.append(f"- The model does **not** beat the naive 'same as previous {unit}' baseline, so it adds little over a simple rule here.")
    st.markdown("\n".join(lines))

    st.subheader("Evaluation table")
    show_table(round_numeric(test_df), height=360)

    summary = pd.DataFrame({
        "Metric": ["MAE", "RMSE", "R2", "Baseline MAE (previous period)", "Train periods", "Test periods", "Granularity"],
        "Value": [m["MAE"], m["RMSE"], m["R2"] if m["R2"] is not None else "N/A", m["Baseline MAE"],
                  bundle["n_train"], bundle["n_test"], bundle["gran"]],
    })
    c1, c2 = st.columns(2)
    with c1:
        download_button("Download test predictions (CSV)", test_df.to_csv(index=False).encode("utf-8"), "model_evaluation_predictions.csv")
    with c2:
        download_button("Download metrics summary (CSV)", summary.to_csv(index=False).encode("utf-8"), "model_evaluation_metrics.csv")


# =============================================================================
# PAGE: BUSINESS RECOMMENDATIONS
# =============================================================================

LEVEL_ORDER = {"risk": 0, "watch": 1, "positive": 2, "info": 3, "todo": 4}
LEVEL_ICON = {"risk": "🔴", "watch": "🟡", "positive": "🟢", "info": "🔵"}
LEVEL_LABEL = {"risk": "Needs attention", "watch": "Watch", "positive": "Positive", "info": "Insight"}


def build_recommendations(ds):
    """Every item below is derived from calculations on the uploaded data."""
    sales, info = ds["sales"], ds["info"]
    recs, gaps = [], []

    def add(level, title, evidence, action):
        recs.append({"Level": level, "Title": title, "Evidence": evidence, "Suggested action": action})

    # ---- revenue trend ----
    if "Date" in sales.columns and sales["Date"].notna().any():
        daily = revenue_series(sales, ds["key"], "Daily")
        if len(daily) >= 60:
            last, prev = float(daily.iloc[-30:].sum()), float(daily.iloc[-60:-30].sum())
            if prev > 0:
                change = (last - prev) / prev * 100
                evidence = (f"Revenue in the latest 30 days ({daily.index[-30]:%d %b %Y} to {daily.index[-1]:%d %b %Y}) was "
                            f"{money(last)} versus {money(prev)} in the 30 days before ({change:+.1f}%).")
                if change <= -10:
                    add("risk", "Revenue trend is declining", evidence,
                        "Investigate which products, customers or periods drove the drop and review pricing, stock and promotions.")
                elif change >= 10:
                    add("positive", "Revenue trend is growing", evidence,
                        "Identify what is driving growth and make sure stock and capacity can support it.")
                else:
                    add("info", "Revenue is broadly stable", evidence, "Look for opportunities to grow through top products and best customers.")
        else:
            gaps.append("At least 60 days of dated sales are needed to compare recent revenue trends.")
    else:
        gaps.append("A date column is needed for trend analysis and forecasting.")

    # ---- product concentration ----
    if "Product" in sales.columns:
        prod = sales.groupby("Product", observed=True)["Revenue"].sum().sort_values(ascending=False)
        total = float(prod.sum())
        if total > 0 and len(prod) > 0:
            top1_name, top1 = str(prod.index[0]), float(prod.iloc[0]) / total * 100
            top5 = float(prod.head(5).sum()) / total * 100
            evidence = (f"'{top1_name}' is the best seller with {top1:.1f}% of revenue; the top 5 of {len(prod):,} products "
                        f"contribute {top5:.1f}%.")
            if top5 >= 50 and len(prod) > 5:
                add("watch", "Sales depend on a few products", evidence,
                    "Protect supply of the top products and test promotions to broaden sales across the range.")
            else:
                add("info", "Top products identified", evidence, "Keep top sellers well stocked and use them in bundles or promotions.")
    else:
        gaps.append("A product column is needed for product-level recommendations.")

    # ---- customers ----
    if "Customer" in sales.columns:
        cust = customer_summary(sales, ds["key"])
        if len(cust) >= 5:
            ordered = cust["Revenue"].sort_values(ascending=False)
            top_n = max(1, int(np.ceil(len(ordered) * 0.2)))
            share = float(ordered.head(top_n).sum() / ordered.sum() * 100)
            evidence = f"The top 20% of customers ({top_n:,} of {len(ordered):,}) generate {share:.1f}% of revenue."
            if share >= 70:
                add("watch", "A small customer group contributes most revenue", evidence,
                    "Introduce loyalty or account-management actions to retain these customers and reduce dependency.")
            else:
                add("info", "Revenue is reasonably spread across customers", evidence, "Focus on moving mid-value customers upwards.")
            repeat = float((cust["Orders"] >= 2).mean() * 100)
            ev = f"{repeat:.1f}% of customers placed 2 or more orders."
            if repeat < 30:
                add("watch", "Low repeat-purchase rate", ev, "Consider follow-up offers or reminders to encourage second purchases.")
            else:
                add("positive", "Healthy repeat-purchase rate", ev, "Maintain retention activity and reward repeat buyers.")
    else:
        gaps.append("A customer column is needed for customer-based recommendations.")

    seg = st.session_state.get("segments")
    if seg and seg["key"] == ds["key"]:
        table = seg["table"]
        top_label = "Tier 1 - Top"
        top = table[table["Segment"] == top_label]
        if len(top):
            rev_share = float(top["Monetary"].sum() / table["Monetary"].sum() * 100)
            add("positive" if rev_share >= 30 else "info", "Top customer group identified",
                f"The strongest RFM group has {len(top):,} customers ({len(top) / len(table) * 100:.1f}%) and contributes {rev_share:.1f}% of revenue; "
                f"their average recency is {top['Recency'].mean():.0f} days.",
                "Prioritise this group for retention offers and early access to new products.")
    elif "Customer" in sales.columns and "Date" in sales.columns:
        add("todo", "Customer segments not generated yet",
            "Open the Customer Intelligence page to create RFM segments.", "Segment-based recommendations will then appear here.")

    # ---- anomalies ----
    anomaly = st.session_state.get("anomaly")
    if anomaly and anomaly["key"] == ds["key"]:
        flags = anomaly["flags"]
        n_unusual = int(flags.sum())
        share = float(sales["Revenue"].to_numpy()[flags].sum() / sales["Revenue"].sum() * 100)
        add("watch" if n_unusual else "info", "Unusual transactions require review",
            f"{n_unusual:,} of {len(flags):,} transactions ({n_unusual / len(flags) * 100:.2f}%) were flagged, carrying {share:.1f}% of revenue.",
            "Check the highest-scoring transactions against original invoices. A flag is a statistical outlier, not proof of fraud.")
    else:
        add("todo", "Anomaly detection not run yet", "Open the Anomaly Detection page and run the model.",
            "Results will then appear here.")

    # ---- returns / cancellations ----
    if info["returns_rows"] > 0:
        share = info["returns_rows"] / info["n_raw"] * 100
        add("watch" if share >= 5 else "info", "Returns or cancellations present",
            f"{info['returns_rows']:,} rows ({share:.1f}%) are cancelled invoices or have zero/negative quantity and were excluded from revenue.",
            "Review reasons for returns and cancellations; a high share can point to product, delivery or pricing issues.")

    # ---- forecast ----
    bundle = st.session_state.get("forecast")
    if bundle and bundle.get("key") == ds["key"]:
        hist, fc, m = bundle["history"], bundle["forecast_df"], bundle["metrics"]
        h = bundle["horizon"]
        unit = GRAN_CFG[bundle["gran"]]["unit"]
        recent = float(hist.iloc[-h:].mean()) if len(hist) >= h else None
        if recent and recent > 0:
            change = (float(fc["Predicted Revenue"].mean()) - recent) / recent * 100
            reliable = m["R2"] is not None and m["R2"] > 0 and m["MAE"] < m["Baseline MAE"]
            note = "" if reliable else " The model's test performance is weak, so treat this as indicative only."
            evidence = (f"Forecast average is {money(float(fc['Predicted Revenue'].mean()))} per {unit} versus "
                        f"{money(recent)} in the last {h} {unit}s ({change:+.1f}%).{note}")
            if change <= -10:
                add("risk" if reliable else "watch", "Forecast indicates possible revenue decline", evidence,
                    "Plan promotions, cost control or inventory adjustments, and re-check as new data arrives.")
            elif change >= 10:
                add("positive" if reliable else "info", "Forecast indicates possible revenue growth", evidence,
                    "Prepare stock and staffing for higher demand, and re-check as new data arrives.")
            else:
                add("info", "Forecast indicates stable revenue", evidence, "Maintain current plans and keep monitoring.")
    else:
        add("todo", "Revenue forecast not generated yet", "Open the Revenue Prediction page and generate a forecast.",
            "Forecast-based recommendations will then appear here.")

    # ---- profit / missing data ----
    if "Profit" in sales.columns and sales["Profit"].notna().any():
        profit, revenue = float(sales["Profit"].sum()), float(sales["Revenue"].sum())
        margin = profit / revenue * 100 if revenue else 0
        add("risk" if profit < 0 else "info", "Profit information available",
            f"Reported profit is {money(profit)} ({margin:.1f}% of revenue).",
            "Review low-margin products and discounting." if margin < 10 else "Maintain margins while growing sales.")
    else:
        gaps.append("Cost, expense or profit data is required to measure profitability. The current analysis covers sales revenue only.")

    return recs, gaps


def page_recommendations(ds):
    page_header("Business Recommendations", "Insights generated from the calculations on your dataset.")
    recs, gaps = build_recommendations(ds)
    recs.sort(key=lambda r: LEVEL_ORDER[r["Level"]])

    counts = {lvl: sum(1 for r in recs if r["Level"] == lvl) for lvl in LEVEL_ORDER}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Needs attention", counts["risk"])
    c2.metric("Watch", counts["watch"])
    c3.metric("Positive", counts["positive"])
    c4.metric("Insights", counts["info"])
    todo = [r for r in recs if r["Level"] == "todo"]
    recs = [r for r in recs if r["Level"] != "todo"]

    for rec in recs:
        with st.container(border=True):
            st.markdown(f"**{LEVEL_ICON[rec['Level']]} {rec['Title']}** &nbsp;·&nbsp; _{LEVEL_LABEL[rec['Level']]}_")
            st.write(rec["Evidence"])
            st.caption(f"Suggested action: {rec['Suggested action']}")

    if todo:
        st.subheader("Next steps to unlock more insights")
        for rec in todo:
            st.markdown(f"- **{rec['Title']}.** {rec['Evidence']}")

    if gaps:
        st.subheader("Additional data required")
        for gap in gaps:
            st.markdown(f"- {gap}")

    if recs:
        download_button("Download recommendations (CSV)", pd.DataFrame(recs).to_csv(index=False).encode("utf-8"),
                        "business_recommendations.csv")


# =============================================================================
# MAIN
# =============================================================================

def render_app():
    st.set_page_config(page_title=APP_NAME, page_icon="💼", layout="wide")
    inject_css()
    init_state()

    keep_widget_state()
    st.session_state.setdefault("page", PAGES[0])
    ds = st.session_state["ds"]

    # ---------------- sidebar ----------------
    page = st.session_state["page"]
    render_brand()
    # Navigation appears once data is loaded, so the uploader is in view on first launch
    for group, names in (NAV_GROUPS.items() if ds is not None else []):
        st.sidebar.markdown(f'<div class="fg-section">{group}</div>', unsafe_allow_html=True)
        for name in names:
            with st.sidebar:
                button(name, key=f"nav_{name}", on_click=go_to, args=(name,), icon=NAV_ICONS[name],
                       type="primary" if name == page else "secondary")
    if ds is not None:
        st.sidebar.divider()

    st.sidebar.markdown('<div class="fg-section">Dataset</div>', unsafe_allow_html=True)
    uploaded = st.sidebar.file_uploader(
        "Upload a CSV or Excel file", type=["csv", "xlsx"], key=f"uploader_{st.session_state['uploader_n']}",
        help="The uploader transfers the file to the app. The progress bar shown later reflects the actual processing stages.",
    )
    st.sidebar.text_input("Currency symbol (optional)", key="currency", max_chars=3,
                          help="Shown before money values, e.g. ₹ or $. Leave empty for plain numbers.")

    ctx = resolve_setup_context(uploaded, ds)
    ds = st.session_state["ds"]

    if ds is not None:
        info = ds["info"]
        st.sidebar.markdown(
            f'<div class="fg-file"><b>{html.escape(ds["filename"])}</b><br>'
            f'<span>{info["valid_rows"]:,} valid records · {info["n_cols"]} columns</span></div>',
            unsafe_allow_html=True,
        )
        if st.sidebar.button("Change column mapping", key="btn_edit_map"):
            st.session_state["edit_mapping"] = True
            st.rerun()
        if st.sidebar.button("Remove Dataset", key="btn_remove"):
            st.session_state["ds"] = None
            st.session_state["edit_mapping"] = False
            st.session_state["uploader_n"] += 1
            reset_results()
            st.cache_data.clear()
            st.rerun()
    elif uploaded is None:
        st.sidebar.info("No dataset loaded.")

    # ---------------- main area ----------------
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)

    if ctx is not None:
        render_setup(ctx)
        return

    if ds is None:
        page_header(f"Welcome to {APP_NAME}", "All dashboards, models and recommendations are generated from your own data.")
        steps = [("1. Upload", "Add a CSV or Excel sales file from the sidebar."),
                 ("2. Check columns", "Review the preview and detected columns, then click Process Dataset."),
                 ("3. Explore", "View performance, risks, customers and forecasts.")]
        for column, (title, text) in zip(st.columns(3), steps):
            with column.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(text)
        st.markdown(
            "**Typical columns:** date, customer ID, invoice/order ID, product, quantity, unit price "
            "(or a total sales amount). Column names are detected automatically and can be corrected."
        )
        return

    pages = {
        "Dashboard": page_dashboard,
        "Dataset Analysis": page_dataset_analysis,
        "Anomaly Detection": page_anomaly,
        "Customer Intelligence": page_customers,
        "Revenue Prediction": page_prediction,
        "Model Evaluation": page_evaluation,
        "Business Recommendations": page_recommendations,
    }
    try:
        pages[page](ds)
    except Exception as error:  # last-resort guard so one page never crashes the app
        st.error("This page could not be displayed. Try 'Change column mapping' in the sidebar, or upload the file again.")
        with st.expander("Technical details"):
            st.exception(error)


def main():
    render_app()
    render_footer()


if __name__ == "__main__":
    main()