import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# Page config
st.set_page_config(
    page_title="House Price & Renovation ROI Estimator",
    page_icon="🏠",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load("model.joblib")
    with open("model_metadata.json", "r") as f:
        metadata = json.load(f)
    return model, metadata


model, metadata = load_artifacts()
REF_YEAR = int(metadata["reference_year"])

KITCHEN_LABELS = {
    "Fa": "Fair",
    "TA": "Typical / Average",
    "Gd": "Good",
    "Ex": "Excellent",
}

# Header
st.title("🏠 House Price Estimator & Renovation ROI Simulator")
st.markdown(
    f"Powered by a **Scikit-Learn Ridge Regression Pipeline** trained on the Ames Housing dataset "
    f"(Test $R^2$: **{metadata['metrics']['r2']:.2f}** | MAE: **${metadata['metrics']['mae']:,.0f}**)."
)

# Sidebar: Current Home Specifications
st.sidebar.header("1. Current Property Details")

neighborhood = st.sidebar.selectbox("Neighborhood", metadata["neighborhoods"])
overall_qual = st.sidebar.slider("Overall Material & Finish Quality (1–10)", 1, 10, 6)
kitchen_qual = st.sidebar.selectbox(
    "Kitchen Quality",
    options=["Fa", "TA", "Gd", "Ex"],
    index=1,
    format_func=lambda x: f"{x} - {KITCHEN_LABELS[x]}",
)

col_s1, col_s2 = st.sidebar.columns(2)
gr_liv_area = col_s1.number_input("Living Area (sq ft)", 400, 5000, 1500, step=50)
total_bsmt_sf = col_s2.number_input("Basement (sq ft)", 0, 3000, 800, step=50)

col_s3, col_s4 = st.sidebar.columns(2)
full_bath = col_s3.number_input("Full Baths", 0, 5, 2)
half_bath = col_s4.number_input("Half Baths", 0, 4, 1)

col_s5, col_s6 = st.sidebar.columns(2)
bedrooms = col_s5.number_input("Bedrooms", 0, 8, 3)
garage_cars = col_s6.number_input("Garage (Cars)", 0, 4, 2)

fireplaces = st.sidebar.slider("Fireplaces", 0, 4, 1)

col_s7, col_s8 = st.sidebar.columns(2)
year_built = col_s7.number_input("Year Built", 1880, REF_YEAR, 1995)
year_remod = col_s8.number_input("Last Remodeled", 1880, REF_YEAR, 2000)

# Ensure remodel year is never earlier than year built without crashing widget bounds
effective_remod_year = max(year_built, year_remod)
if year_remod < year_built:
    st.sidebar.caption(f"ℹ️ Remodel year adjusted to {effective_remod_year} (matches Year Built).")

# Build current property DataFrame
current_house = pd.DataFrame([{
    "Neighborhood": neighborhood,
    "OverallQual": overall_qual,
    "GrLivArea": gr_liv_area,
    "TotalBsmtSF": total_bsmt_sf,
    "GarageCars": garage_cars,
    "FullBath": full_bath,
    "HalfBath": half_bath,
    "BedroomAbvGr": bedrooms,
    "KitchenQual": kitchen_qual,
    "Fireplaces": fireplaces,
    "YearBuilt": year_built,
    "YearRemodAdd": effective_remod_year,
    "YrSold": REF_YEAR,
}])

current_price = float(model.predict(current_house)[0])

# Main Section: Current Estimate + Renovation Simulator
st.divider()
col_est, col_sim = st.columns([1, 1.4], gap="large")

with col_est:
    st.subheader("📊 Current Valuation")
    st.metric(label="Estimated Market Value", value=f"${current_price:,.0f}")
    mae = metadata["metrics"]["mae"]
    st.caption(f"Typical model margin (±MAE): **${max(0, current_price - mae):,.0f} – ${current_price + mae:,.0f}**")

    st.markdown("#### Property Summary")
    st.dataframe(
        pd.DataFrame({
            "Feature": ["Total Sq Ft", "Total Bathrooms", "House Age", "Years Since Remodel"],
            "Value": [
                f"{gr_liv_area + total_bsmt_sf:,} sq ft",
                f"{full_bath + 0.5 * half_bath:.1f}",
                f"{REF_YEAR - year_built} yrs",
                f"{REF_YEAR - effective_remod_year} yrs",
            ],
        }),
        hide_index=True,
        use_container_width=True,
    )

with col_sim:
    st.subheader("🔨 Renovation ROI Simulator")
    st.write("Select upgrades below to simulate how renovations affect your home's value.")

    r1, r2 = st.columns(2)
    with r1:
        add_sqft = st.number_input("Add Living Area (+sq ft)", 0, 1500, 0, step=50)
        add_garage = st.checkbox("Expand Garage (+1 Car)", disabled=(garage_cars >= 4))
        upgrade_kitchen = st.checkbox("Upgrade Kitchen to Excellent (Ex)", disabled=(kitchen_qual == "Ex"))
    with r2:
        add_bath = st.checkbox("Add 1 Full Bathroom")
        add_fireplace = st.checkbox("Add a Fireplace")
        upgrade_quality = st.slider(
            "Boost Overall Quality (+points)",
            min_value=0,
            max_value=3,
            value=0,
            disabled=(overall_qual >= 10),
        )

    renovation_cost = st.number_input(
        "Estimated Renovation Cost ($)", min_value=0, max_value=500000, value=25000, step=1000
    )

    # Apply selected upgrades safely using .clip() on Pandas Series
    renovated_house = current_house.copy()
    renovated_house["GrLivArea"] = renovated_house["GrLivArea"] + add_sqft
    if add_bath:
        renovated_house["FullBath"] = renovated_house["FullBath"] + 1
    if add_garage:
        renovated_house["GarageCars"] = (renovated_house["GarageCars"] + 1).clip(upper=4)
    if add_fireplace:
        renovated_house["Fireplaces"] = renovated_house["Fireplaces"] + 1
    if upgrade_kitchen:
        renovated_house["KitchenQual"] = "Ex"
    if upgrade_quality > 0:
        renovated_house["OverallQual"] = (renovated_house["OverallQual"] + upgrade_quality).clip(upper=10)

    any_upgrade = any([
        add_sqft > 0,
        add_bath,
        add_garage,
        add_fireplace,
        upgrade_kitchen,
        upgrade_quality > 0,
    ])
    if any_upgrade:
        renovated_house["YearRemodAdd"] = REF_YEAR

    new_price = float(model.predict(renovated_house)[0])
    value_added = new_price - current_price
    net_gain = value_added - renovation_cost
    roi_pct = ((value_added - renovation_cost) / renovation_cost * 100) if renovation_cost > 0 else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Post-Renovation Value", f"${new_price:,.0f}", f"${value_added:+,.0f}")
    m2.metric("Net Profit / Loss", f"${net_gain:,.0f}")
    m3.metric("Estimated ROI", f"{roi_pct:.1f}%")

# Bottom Section: Single-Upgrade Value Comparison Chart
st.divider()
st.subheader("💡 Which Single Upgrade Adds the Most Value to *This* House?")

scenarios = {
    "Add 250 sq ft Living Area": lambda d: d.assign(GrLivArea=d["GrLivArea"] + 250, YearRemodAdd=REF_YEAR),
    "Kitchen -> Excellent": lambda d: d.assign(KitchenQual="Ex", YearRemodAdd=REF_YEAR),
    "+1 Overall Quality": lambda d: d.assign(OverallQual=(d["OverallQual"] + 1).clip(upper=10), YearRemodAdd=REF_YEAR),
    "Add 1 Full Bath": lambda d: d.assign(FullBath=d["FullBath"] + 1, YearRemodAdd=REF_YEAR),
    "Add 1 Garage Space": lambda d: d.assign(GarageCars=(d["GarageCars"] + 1).clip(upper=4), YearRemodAdd=REF_YEAR),
    "Add 1 Fireplace": lambda d: d.assign(Fireplaces=d["Fireplaces"] + 1, YearRemodAdd=REF_YEAR),
}

impact_rows = []
for label, transform_fn in scenarios.items():
    sim_df = transform_fn(current_house.copy())
    delta = float(model.predict(sim_df)[0]) - current_price
    impact_rows.append({"Upgrade": label, "Estimated Value Added ($)": round(delta, 0)})

impact_df = pd.DataFrame(impact_rows).sort_values("Estimated Value Added ($)", ascending=True)

fig = px.bar(
    impact_df,
    x="Estimated Value Added ($)",
    y="Upgrade",
    orientation="h",
    text_auto="$,.0f",
    color="Estimated Value Added ($)",
    color_continuous_scale="Teal",
)
fig.update_layout(showlegend=False, height=340, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, use_container_width=True)