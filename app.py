import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="AI-Powered Sales Forecasting",
    page_icon="📊",
    layout="wide"
)

st.title("AI-Powered Weekly Sales Forecasting")
st.caption("Bhat-Bhateni Supermarket | Prototype using Walmart M5 data")

@st.cache_data
def load_sales():
    return pd.read_parquet("deployment/weekly_sales.parquet")

sales = load_sales()

st.sidebar.header("Product Selection")

store = st.sidebar.selectbox(
    "Select Store",
    sorted(sales["store_id"].unique())
)

products = sorted(
    sales.loc[sales["store_id"] == store, "item_id"].unique()
)

product = st.sidebar.selectbox("Select Product", products)

selected = sales[
    (sales["store_id"] == store) &
    (sales["item_id"] == product)
].sort_values("week_start")


st.subheader("Sales Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Average Weekly Sales (Last 12 Weeks)",
        f"{selected['units_sold'].tail(12).mean():.1f} units"
    )

with col2:
    st.metric(
        "Last Recorded Weekly Sales",
        f"{selected['units_sold'].iloc[-1]:.0f} units"
    )

with col3:
    st.metric(
        "Historical Weeks Available (Selected Product & Store)",
        f"{len(selected)}"
    )
st.subheader("Historical Weekly Sales")

st.line_chart(
    selected.set_index("week_start")["units_sold"],
    x_label="Week Starting",
    y_label="Units Sold",
    width="stretch"
)

import json
import joblib
import numpy as np
from xgboost import XGBRegressor

# Load saved forecasting components
@st.cache_resource
def load_model():
    model = XGBRegressor()
    model.load_model("deployment/xgboost_model.json")

    encoder = joblib.load("deployment/encoder.joblib")

    with open("deployment/config.json") as f:
        config = json.load(f)

    return model, encoder, config


@st.cache_data
def load_calendar():
    return pd.read_parquet("deployment/weekly_calendar.parquet")


model, encoder, config = load_model()
calendar = load_calendar()

# Forecast origin: last available sales week
origin = selected["week_start"].max()

# Create historical sales features
history_features = {
    f"history_{lag}": selected["units_sold"].iloc[-lag]
    for lag in config["historical_lags"]
}

# Prepare four future weeks
future = pd.DataFrame({
    "horizon": [1, 2, 3, 4],
    "target_week": [
        origin + pd.Timedelta(weeks=h)
        for h in range(1, 5)
    ]
})

# Attach future calendar features
calendar_features = calendar.rename(columns={
    "week_start": "target_week",
    "has_event": "target_has_event",
    "month": "target_month",
    "year": "target_year",
    "week_of_year": "target_week_of_year"
})

future = future.merge(
    calendar_features,
    on="target_week",
    how="left",
    validate="many_to_one"
)

# Add product and store identifiers
for col in config["cat_cols"]:
    future[col] = selected.iloc[-1][col]

# Add historical sales features
for col, value in history_features.items():
    future[col] = value

# Encode categorical variables
future[config["cat_cols"]] = encoder.transform(
    future[config["cat_cols"]]
)

# Generate predictions
X_future = future[config["feature_cols"]]

if X_future.isnull().any().any():
    st.error("Missing forecasting features.")
    st.stop()

predictions = np.maximum(model.predict(X_future), 0)

# Display forecast results
st.subheader("Four-Week Sales Forecast")

forecast_start = future["target_week"].min()
forecast_end = future["target_week"].max() + pd.Timedelta(days=6)

# Last historical sales week (Saturday to Friday)
historical_end = origin + pd.Timedelta(days=6)

st.caption(
    f"Last Historical Sales Week: "
    f"{origin:%b %d}–{historical_end:%b %d, %Y} | "
    f"Forecast Period: "
    f"{forecast_start:%b %d}–{forecast_end:%b %d, %Y}"
)

forecast_results = pd.DataFrame({
    "Forecast Week": [f"Week {h}" for h in future["horizon"]],
    "Sales Period": [
        f"{start:%b %d, %Y} – "
        f"{start + pd.Timedelta(days=6):%b %d, %Y}"
        for start in future["target_week"]
    ],
    "Predicted Units": predictions
})

st.dataframe(
    forecast_results.style.format({
        "Predicted Units": "{:.2f}"
    }),
    hide_index=True,
    width="stretch"
)

st.metric(
    "Total Forecasted Sales (4 Weeks)",
    f"{predictions.sum():.2f} units"
)

st.caption(
    "Demonstration forecasts based on historical Walmart M5 data. "
    "These are not current Bhat-Bhateni sales predictions."
)
import plotly.graph_objects as go

st.subheader("Historical Sales vs. Forecasted Sales")

# Show the most recent 12 weeks
recent_sales = selected.tail(12)

fig = go.Figure()

# Historical sales, extending through the last historical week
historical_dates = recent_sales["week_start"].tolist()
historical_values = recent_sales["units_sold"].tolist()

# Extend the last weekly observation through Friday
historical_dates.append(
    recent_sales["week_start"].iloc[-1] + pd.Timedelta(days=6)
)
historical_values.append(historical_values[-1])

fig.add_trace(go.Scatter(
    x=historical_dates,
    y=historical_values,
    mode="lines+markers",
    name="Historical Sales",
    line=dict(color="#2563EB", width=3),
    marker=dict(size=[7] * len(recent_sales) + [0]),
    customdata=[
        f"{date:%b %d, %Y}"
        for date in recent_sales["week_start"]
    ] + [f"{recent_sales['week_start'].iloc[-1]:%b %d, %Y}"],
    hovertemplate=(
        "Week Starting: %{customdata}"
        "<br>Historical Sales: %{y:.0f} units"
        "<extra></extra>"
    )
))


# Forecasted sales: line and markers
fig.add_trace(go.Scatter(
    x=future["target_week"],
    y=predictions,
    mode="lines+markers",
    name="Forecasted Sales",
    line=dict(
        color="#F97316",
        width=3,
        dash="dash"
    ),
    marker=dict(size=8),
    hovertemplate=(
    "Week Starting: %{x|%b %d, %Y}"
    "<br>Forecast: %{y:.2f} units"
    "<extra></extra>"
)
))

# Mark where forecasting begins
fig.add_vline(
    x=future["target_week"].iloc[0].timestamp() * 1000,
    line_dash="dot",
    line_color="gray",
    opacity=0.6
)

fig.update_layout(
    xaxis_title="Week Starting",
    yaxis_title="Units Sold",
    hovermode="closest",
    legend=dict(orientation="h", y=1.12),
    margin=dict(l=20, r=20, t=50, b=20),
    height=420
)

st.plotly_chart(fig, use_container_width=True)

from google import genai

st.subheader("AI-Generated Business Insights")

st.caption(
    "Gemini interprets XGBoost forecasts and suggests possible "
    "business actions. Recommendations require human review."
)

if st.button("Generate AI Business Insights"):

    with st.spinner("Analyzing sales forecasts..."):

        try:
            client = genai.Client(
                api_key=st.secrets["GEMINI_API_KEY"]
            )

            # Historical sales summary
            recent_avg = selected["units_sold"].tail(4).mean()
            previous_avg = selected["units_sold"].tail(8).head(4).mean()

            # Prepare forecast information
            forecast_summary = "\n".join(
                f"{date:%Y-%m-%d}: {pred:.2f} units"
                for date, pred in zip(
                    future["target_week"], predictions
                )
            )

            prompt = f"""
            You are a retail business analyst.

            Analyze the following historical Walmart M5 sales
            information and XGBoost forecasts.

            Store: {store}
            Product: {product}

            Average weekly sales (latest 4 weeks):
            {recent_avg:.2f} units

            Average weekly sales (preceding 4 weeks):
            {previous_avg:.2f} units

            Four-week sales forecasts:
            {forecast_summary}

            Provide a concise business analysis with:

            1. Sales Forecast Summary
               Explain the expected sales pattern.

            2. Demand Trend
               Compare recent historical sales with forecasts.

            3. Inventory Planning
               Suggest practical actions for reviewing
               inventory and replenishment needs.

            4. Business Recommendations
               Provide two specific recommendations.

            Important rules:
            - Use only the supplied information.
            - Do not invent inventory levels or stockout causes.
            - Do not claim forecasts are guaranteed.
            - Do not recommend exact order quantities.
            - Clearly distinguish predictions from actual sales.
            - Use cautious language when interpreting forecasted demand.
            - Do not assume that zero sales indicate zero customer demand.
            - Keep the response under 200 words.
            - Use clear, professional language.
            """

            import time
            from google.genai import errors

            response = None

            for attempt in range(3):
                try:
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt
                    )
                    break

                except errors.ServerError as e:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** (attempt + 1))

            if response.text:
                st.markdown(response.text)
            else:
                st.warning(
                    "Gemini did not return a response."
                )

        except Exception as e:
            st.error(f"Unable to generate insights: {e}")