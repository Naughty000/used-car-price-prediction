import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Used Car Price Estimator", layout="wide", initial_sidebar_state="collapsed")

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MODEL_PATH = os.path.join(ROOT, "models", "best_model.joblib")
META_PATH = os.path.join(ROOT, "models", "model_metadata.json")
RESULT_DIR = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
import car_features  # noqa: E402

NAVY, BLUE, STEEL = "#12263F", "#1D4E89", "#5B7C99"
TEAL, CORAL, AMBER = "#2F7F79", "#B23A48", "#C9A227"

st.markdown(
    """
    <style>
    .stApp {background: #F5F7FA;}
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1250px;}
    #MainMenu, footer {visibility: hidden;}
    .hero {background: linear-gradient(120deg, #12263F 0%, #1D4E89 100%); padding: 1.5rem 1.8rem;
           border-radius: 10px; color: white; margin-bottom: 1.1rem; border-bottom: 4px solid #C9A227;}
    .hero h1 {margin: 0; font-size: 1.8rem; font-weight: 700; color: white; padding: 0;}
    .hero p {margin: .35rem 0 0 0; font-size: .95rem; color: #C9D6E6;}
    .kpi {background: white; border: 1px solid #D9E1EA; border-left: 4px solid var(--c); border-radius: 8px;
          padding: .85rem 1rem; height: 100%;}
    .kpi .label {font-size: .72rem; color: #5F6B7A; text-transform: uppercase; letter-spacing: .05em;}
    .kpi .value {font-size: 1.55rem; font-weight: 700; color: #12263F; line-height: 1.25;}
    .kpi .note {font-size: .75rem; color: #5F6B7A;}
    .price-card {background: white; border: 1px solid #D9E1EA; border-left: 6px solid #1D4E89; border-radius: 10px;
                 padding: 1.2rem 1.5rem; margin-top: .6rem;}
    .price-card .label {font-size: .8rem; color: #5F6B7A; text-transform: uppercase; letter-spacing: .06em;}
    .price-card .price {font-size: 2.4rem; font-weight: 800; color: #12263F; line-height: 1.2;}
    .price-card .range {font-size: .95rem; color: #3E4C5E;}
    .section-title {font-size: 1.05rem; font-weight: 700; color: #12263F; margin: 1.1rem 0 .5rem 0;
                    padding-bottom: .25rem; border-bottom: 1px solid #D9E1EA;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------- helpers
def inr(value):
    """Rupees with Indian digit grouping, for example Rs 4,73,729."""
    n = int(round(value))
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return f"Rs {'-' if n < 0 else ''}{s}"


def kpi(label, value, note, color):
    return (f'<div class="kpi" style="--c:{color}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="note">{note}</div></div>')


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta():
    with open(META_PATH) as f:
        return json.load(f)


@st.cache_data
def load_csv(name, index_col=None):
    path = os.path.join(RESULT_DIR, name)
    return pd.read_csv(path, index_col=index_col) if os.path.exists(path) else None


def predict(model, meta, car):
    X = car_features.prepare_inputs(car, meta["reference_year"], meta["input_columns"])
    return float(model.predict(X)[0])


def curve(model, meta, car, field, values):
    rows = [car_features.prepare_inputs({**car, field: v}, meta["reference_year"], meta["input_columns"]) for v in values]
    return model.predict(pd.concat(rows, ignore_index=True))


def style(fig, title, height=360):
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=NAVY), x=0.01), height=height,
                      margin=dict(l=10, r=10, t=55, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Segoe UI, Helvetica, Arial, sans-serif", size=12, color="#3E4C5E"),
                      legend=dict(orientation="h", y=-0.2, x=0, title_text=""))
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E5EAF0")
    return fig


def show(fig):
    with st.container(border=True):
        st.plotly_chart(fig, config={"displaylogo": False})


# ---------------------------------------------------------------------- page
missing = [p for p in (MODEL_PATH, META_PATH) if not os.path.exists(p)]
if missing:
    st.error("Missing model files: " + ", ".join(os.path.relpath(p, ROOT) for p in missing)
             + ". Upload the models folder to the repository.")
    st.stop()

model, meta = load_model(), load_meta()
opts, ranges, tm = meta["options"], meta["typical_ranges"], meta["test_metrics"]

st.markdown(
    f"""
    <div class="hero">
      <h1>Used Car Price Estimator</h1>
      <p>Enter the details of a used car and get an estimated selling price from a {meta['model_name']} model
      trained on {meta['training_rows']:,} listings</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_model, tab_how = st.tabs(["Estimate a price", "Model performance", "How it works"])

# ----------------------------------------------------------- estimate a price
with tab_predict:
    mid = lambda col: float(np.mean(ranges[col]))
    with st.form("car"):
        a, b, c = st.columns(3)
        brand = a.selectbox("Brand", opts["brand"], index=opts["brand"].index("Maruti") if "Maruti" in opts["brand"] else 0)
        year = b.slider("Year of manufacture", meta["year_range"][0], meta["year_range"][1], min(2015, meta["year_range"][1]))
        km = c.number_input("Kilometres driven", 0, 1_000_000, 50_000, step=1_000)
        d, e, f = st.columns(3)
        fuel = d.selectbox("Fuel", opts["fuel"])
        transmission = e.selectbox("Transmission", opts["transmission"])
        seller = f.selectbox("Seller type", opts["seller_type"])
        g, h, i = st.columns(3)
        owner = g.selectbox("Owner", opts["owner"], index=1 if len(opts["owner"]) > 1 else 0)
        seats = h.selectbox("Seats", opts["seats"], index=opts["seats"].index(5) if 5 in opts["seats"] else 0)
        mileage = i.number_input("Mileage (km per litre, or per kg for CNG and LPG)", 1.0, 60.0, round(mid("mileage"), 1), step=0.5)
        j, k, l = st.columns(3)
        engine = j.number_input("Engine size (CC)", 300, 6000, int(round(mid("engine"), -1)), step=50)
        power = k.number_input("Maximum power (bhp)", 20.0, 700.0, round(mid("max_power"), 0), step=5.0)
        torque = l.number_input("Torque (Nm)", 20.0, 1500.0, round(mid("torque_nm"), 0), step=10.0)
        submitted = st.form_submit_button("Estimate the price")

    if submitted:
        car = {"brand": brand, "year": year, "km_driven": float(km), "fuel": fuel, "seller_type": seller,
               "transmission": transmission, "owner": owner, "mileage": float(mileage), "engine": float(engine),
               "max_power": float(power), "torque_nm": float(torque), "seats": float(seats)}
        price = predict(model, meta, car)
        share = meta["test_metrics"]["within_20_percent"]

        left, right = st.columns([1, 1.2])
        with left:
            st.markdown(
                f'<div class="price-card"><div class="label">Estimated selling price</div>'
                f'<div class="price">{inr(price)}</div>'
                f'<div class="range">About {price / 1e5:.2f} lakh. A fair range is {inr(price * 0.8)} to {inr(price * 1.2)}, '
                f'because the model was within 20% of the real price for {share:.0f}% of the cars in its test.</div></div>',
                unsafe_allow_html=True)

            notes = []
            for col, label, value in [("km_driven", "Kilometres driven", km), ("engine", "Engine size", engine),
                                      ("max_power", "Power", power), ("torque_nm", "Torque", torque)]:
                lo, hi = ranges[col]
                if value < lo or value > hi:
                    notes.append(f"{label} is outside the usual range of the data ({lo:,.0f} to {hi:,.0f}).")
            if notes:
                st.warning("The estimate is less reliable here. " + " ".join(notes))
            st.caption("This is a model estimate from past listings. It is a starting point for a negotiation, not a valuation.")

        with right:
            years = list(range(meta["year_range"][0], meta["year_range"][1] + 1))
            by_year = pd.DataFrame({"Year": years, "Estimated price": curve(model, meta, car, "year", years)})
            fig = px.line(by_year, x="Year", y="Estimated price", markers=True, color_discrete_sequence=[BLUE])
            fig.add_scatter(x=[year], y=[price], mode="markers", marker=dict(size=13, color=CORAL), name="Your car")
            show(style(fig, "How the price changes with the year of manufacture", 330))

        kms = list(np.linspace(0, max(km * 2, 150_000), 25))
        by_km = pd.DataFrame({"Kilometres driven": kms, "Estimated price": curve(model, meta, car, "km_driven", kms)})
        fig = px.line(by_km, x="Kilometres driven", y="Estimated price", markers=True, color_discrete_sequence=[TEAL])
        fig.add_scatter(x=[km], y=[price], mode="markers", marker=dict(size=13, color=CORAL), name="Your car")
        show(style(fig, "How the price changes with kilometres driven (all other details the same)", 330))

# --------------------------------------------------------- model performance
with tab_model:
    st.markdown('<div class="section-title">How well does the model work?</div>', unsafe_allow_html=True)
    cards = st.columns(4)
    cards[0].markdown(kpi("Model", meta["model_name"], "chosen by cross-validated R2", NAVY), unsafe_allow_html=True)
    cards[1].markdown(kpi("R2 on the test set", f"{tm['test_r2']:.3f}", f"cross-validated {tm['cv_r2_mean']:.3f}", BLUE), unsafe_allow_html=True)
    cards[2].markdown(kpi("Average error", inr(tm["test_mae"]), "mean absolute error", CORAL), unsafe_allow_html=True)
    cards[3].markdown(kpi("Within 20% of the real price", f"{tm['within_20_percent']:.0f}%", "of the test cars", TEAL), unsafe_allow_html=True)

    comp = load_csv("model_comparison.csv", "Model")
    tune = load_csv("tuning_results.csv", "Model")
    c1, c2 = st.columns(2)
    if comp is not None:
        with c1:
            fig = px.bar(comp.reset_index().sort_values("R2"), x="R2", y="Model", orientation="h",
                         color_discrete_sequence=[BLUE], text_auto=".3f")
            show(style(fig, "R2 of the six models before tuning", 340))
    if tune is not None:
        long = tune[["Baseline R2", "Tuned R2"]].reset_index().melt(id_vars="Model", var_name="Version", value_name="R2")
        with c2:
            fig = px.bar(long, x="Model", y="R2", color="Version", barmode="group", color_discrete_sequence=["#9DB8D2", BLUE])
            fig.update_yaxes(range=[max(0, long["R2"].min() - 0.05), 1])
            show(style(fig, "Before and after tuning", 340))
    perm = load_csv("permutation_importance.csv")
    if perm is not None:
        top = perm.head(10).sort_values("drop_in_r2")
        fig = px.bar(top, x="drop_in_r2", y="feature", orientation="h", color_discrete_sequence=[TEAL],
                     labels={"drop_in_r2": "Drop in R2 when the column is shuffled", "feature": ""})
        show(style(fig, "Which details matter most for the price", 380))
    if comp is not None:
        with st.expander("Full comparison table"):
            st.dataframe(comp.drop(columns=[c for c in ("CV R2 (std)",) if c in comp.columns]).round(3))

# --------------------------------------------------------------- how it works
with tab_how:
    st.markdown('<div class="section-title">From car details to a price</div>', unsafe_allow_html=True)
    st.markdown(f"""
    1. **Your details** are turned into the columns the model was trained on: the car's age, kilometres per year,
       power per litre and the owner history are calculated for you.
    2. **Cleaning and scaling** happen inside the saved model: missing numbers are filled, numbers are put on one
       scale, and categories such as brand and fuel are encoded.
    3. **The {meta['model_name']} model** predicts the logarithm of the price, which is then converted back to rupees.

    **Trained on** {meta['training_rows']:,} listings from the CarDekho dataset, with prices from
    {inr(meta['price_range'][0])} to {inr(meta['price_range'][1])} and years {meta['year_range'][0]} to {meta['year_range'][1]}.
    """)
    st.markdown('<div class="section-title">Limits</div>', unsafe_allow_html=True)
    st.markdown("""
    - The data is a snapshot of one online marketplace, so prices for a different time or place may differ.
    - Condition, accident history, colour and the exact variant are not in the data, so two cars with the same details
      can sell for quite different prices.
    - Cars far outside the usual ranges of the data get a less reliable estimate, and the page warns you about it.
    - The model was trained with the library versions listed below, and should be loaded with the same ones.
    """)
    with st.expander("Library versions used for training"):
        st.json(meta["versions"])

st.caption("Built with Streamlit, scikit-learn and Plotly for the Devixo Solutions AI/ML Internship, Task 03.")
