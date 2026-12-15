import streamlit as st
import altair as alt
import pandas as pd
import numpy as np
import json
from urllib.request import urlopen
from datetime import date
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from io import BytesIO
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from urllib.request import Request
from sklearn.ensemble import RandomForestRegressor

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Foreign Exchange | Financial Analytics",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
div[data-testid="stMetricDelta"] {
    background-color: rgba(0, 229, 168, 0.15) !important;
    border: 1px solid rgba(0, 229, 168, 0.45) !important;
    border-radius: 20px !important;
    padding: 5px 10px !important;
}

div[data-testid="stMetricDelta"] * {
    color: #00E5A8 !important;
    fill: #00E5A8 !important;
    font-weight: 700 !important;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# PROFESSIONAL DARK THEME
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #172337;
    border: 1px solid #26364d;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #aab7c8;
}

[data-testid="stMetricValue"] {
    color: #ffffff;
}

h1, h2, h3 {
    color: #f1f5f9 !important;
}

p, label {
    color: #cbd5e1;
}

hr {
    border-color: #26364d;
}

.stButton button, .stDownloadButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# DATA COLLECTION
# ==========================================

@st.cache_data(ttl=3600)
def fetch_data():

    today = date.today().isoformat()

    url = (
        "https://api.frankfurter.dev/v2/rates"
        "?base=USD&quotes=INR"
        "&from=2000-01-01"
        f"&to={today}"
    )

    with urlopen(url, timeout=30) as response:
        data = json.loads(response.read().decode("utf-8"))

    df = pd.DataFrame(data)

    if df.empty:
        raise ValueError("No historical data available.")

    if "date" not in df.columns or "rate" not in df.columns:
        raise ValueError("API response is missing required columns.")

    df["date"] = pd.to_datetime(df["date"])

    return df.sort_values("date").reset_index(drop=True)

@st.cache_data(ttl=3600)
def fetch_eur_data():

    today = date.today().isoformat()

    url = (
        "https://api.frankfurter.dev/v2/rates"
        "?base=EUR&quotes=INR"
        "&from=2000-01-01"
        f"&to={today}"
    )

    with urlopen(url, timeout=30) as response:
        data = json.loads(response.read().decode("utf-8"))

    eur_df = pd.DataFrame(data)

    if eur_df.empty:
        raise ValueError("No EUR-INR historical data available.")

    if "date" not in eur_df.columns or "rate" not in eur_df.columns:
        raise ValueError("EUR-INR API response is missing required columns.")

    eur_df["date"] = pd.to_datetime(eur_df["date"])

    return eur_df.sort_values("date").reset_index(drop=True)

@st.cache_data(ttl=300)
def fetch_latest_market_rate():

    api_key = st.secrets["EXCHANGERATE_API_KEY"]

    url = "https://api.exchangerate.dev/v1/latest/USD?symbols=INR"

    request = Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "USD-INR-Dashboard/1.0"
        }
    )

    with urlopen(request, timeout=15) as response:
        data = json.loads(response.read().decode("utf-8"))

    if data.get("result") != "success":
        raise ValueError("Latest exchange rate could not be retrieved.")

    return {
        "rate": data["rates"]["INR"],
        "updated_at": data["effective_at"]["INR"],
        "source": data["sources"]["INR"],
        "delayed_minutes": data.get("delayed_minutes", 0),
        "market_session": data["market_session"]
    }

# ==========================================
# LOAD DATA
# ==========================================

try:
    df = fetch_data()
    eur_df = fetch_eur_data()

except Exception as e:
    st.error(f"Data loading error: {e}")
    st.stop()
# ==========================================
# HEADER
# ==========================================

currency = st.selectbox(
    "Select Currency Pair",
    ["USD–INR", "EUR–INR"]
)

if currency == "USD–INR":
    df = fetch_data()
    currency_name = "USD ($) / INR (₹)"
else:
    df = eur_df
    currency_name = "EUR (€) / INR (₹)"

st.title(f" {currency_name}")
st.subheader("Foreign Exchange | Market Intelligence")

st.caption(
    "HISTORICAL EXCHANGE RATE ANALYSIS  •  ECB REFERENCE DATA"
)

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚙️ CONTROL PANEL")

st.sidebar.markdown("### Analysis Period")

min_date = df["date"].min().date()
max_date = df["date"].max().date()

dates = st.sidebar.date_input(
    "Select date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(dates, tuple) and len(dates) == 2:
    start_date, end_date = dates

    filtered_df = df[
        (df["date"].dt.date >= start_date) &
        (df["date"].dt.date <= end_date)
    ]
else:
    filtered_df = df.copy()

if filtered_df.empty:
    st.warning("No data available for this period.")
    st.stop()

st.sidebar.divider()

st.sidebar.markdown("### DATA INFORMATION")
st.sidebar.markdown(f"""
<div style="
    background-color: #172554;
    color: #FFFFFF;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #3B82F6;
    font-size: 15px;
    line-height: 2;
">
    <b style="color: #FFFFFF;">Source:</b> Frankfurter API<br>
    <b style="color: #FFFFFF;">Base:</b> {currency.split("–")[0]}<br>
    <b style="color: #FFFFFF;">Quote:</b> INR
</div>
""", unsafe_allow_html=True)

# ==========================================
# CALCULATIONS
# ==========================================

latest = filtered_df["rate"].iloc[-1]
average = filtered_df["rate"].mean()
highest = filtered_df["rate"].max()
lowest = filtered_df["rate"].min()

if len(filtered_df) > 1:

    first = filtered_df["rate"].iloc[0]

    period_change = ((latest - first) / first) * 100

    daily_change = (
        filtered_df["rate"].pct_change().iloc[-1] * 100
    )

    volatility = (
        filtered_df["rate"].pct_change().std()
        * np.sqrt(252) * 100
    )

else:
    period_change = 0
    daily_change = 0
    volatility = 0

# ==========================================
# MARKET OVERVIEW
# ==========================================

@st.fragment(run_every="5m")
def show_latest_market_rate():

    st.markdown("## 🌐 Latest Market Rate")

    try:
        if currency == "USD–INR":

            market_data = fetch_latest_market_rate()

            st.metric(
                "Latest USD–INR Rate",
                f"₹{market_data['rate']:.4f}"
            )

            st.caption(
                f"Last updated: {market_data['updated_at']} "
                f"| Source: {market_data['source']} "
                f"| Delay: {market_data['delayed_minutes']} minutes"
            )

            st.markdown(
                "Rate data provided by [ExchangeRate.dev](https://exchangerate.dev/)."
            )

        else:

            latest_eur = eur_df.iloc[-1]

            st.metric(
                "Latest EUR–INR Rate",
                f"₹{latest_eur['rate']:.4f}"
            )

            st.caption(
                f"Rate date: {latest_eur['date'].date()} "
                "| Source: Frankfurter daily reference rate"
            )

    except Exception as e:
        st.warning(f"Latest market rate unavailable: {e}")


show_latest_market_rate()
    
st.markdown("## 📊 Market Overview")

st.caption(
    f"Selected period: {filtered_df['date'].min().date()} "
    f"to {filtered_df['date'].max().date()}"
)

c1, c2, c3 = st.columns(3)

card_style = """
background-color: #172554;
padding: 20px;
border-radius: 12px;
border: 1px solid #3B82F6;
min-height: 125px;
"""

with c1:
    st.markdown(f"""
    <div style="{card_style}">
        <div style="color:#CBD5E1;font-size:14px;">
            Period Average
        </div>
        <div style="color:#FFFFFF;font-size:27px;font-weight:bold;">
            ₹{average:.4f}
        </div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div style="{card_style}">
        <div style="color:#CBD5E1;font-size:14px;">
            Period High
        </div>
        <div style="color:#34D399;font-size:27px;font-weight:bold;">
            ₹{highest:.4f}
        </div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div style="{card_style}">
        <div style="color:#CBD5E1;font-size:14px;">
            Period Low
        </div>
        <div style="color:#FCA5A5;font-size:27px;font-weight:bold;">
            ₹{lowest:.4f}
        </div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ==========================================
# MONTHLY EXCHANGE RATE ANALYSIS
# ==========================================

st.markdown("## 📅 Monthly Exchange Rate Analysis")

monthly_df = filtered_df.copy()

monthly_df = monthly_df.sort_values("date")

monthly_df["Month"] = (
    monthly_df["date"].dt.to_period("M").astype(str)
)

monthly_summary = (
    monthly_df.groupby("Month")
    .agg(
        Opening_Rate=("rate", "first"),
        Closing_Rate=("rate", "last"),
        Average_Rate=("rate", "mean"),
        Highest_Rate=("rate", "max"),
        Lowest_Rate=("rate", "min")
    )
    .reset_index()
)

monthly_summary["Monthly Change (%)"] = (
    (
        monthly_summary["Closing_Rate"]
        - monthly_summary["Opening_Rate"]
    )
    / monthly_summary["Opening_Rate"]
) * 100

st.markdown("### Monthly Average Exchange Rate")

monthly_chart = alt.Chart(monthly_summary).mark_bar(
    color="#38BDF8",
    cornerRadiusTopLeft=5,
    cornerRadiusTopRight=5
).encode(
    x=alt.X(
        "Month:N",
        title="Month",
        axis=alt.Axis(
            labelColor="#FFFFFF",
            titleColor="#FFFFFF",
            labelAngle=-45
        )
    ),
    y=alt.Y(
        "Average_Rate:Q",
        title="Average Rate (INR)",
        axis=alt.Axis(
            labelColor="#FFFFFF",
            titleColor="#FFFFFF",
            gridColor="#334155"
        )
    ),
    tooltip=[
        "Month",
        "Average_Rate",
        "Highest_Rate",
        "Lowest_Rate"
    ]
).properties(
    height=350,
    background="#0F172A"
).configure_view(
    strokeOpacity=0
)

st.altair_chart(
    monthly_chart,
    use_container_width=True
)

st.markdown("### Monthly Statistics")

st.dataframe(
    monthly_summary.round(4),
    use_container_width=True,
    hide_index=True
)

st.divider()

# ==========================================
# YEARLY EXCHANGE RATE ANALYSIS
# ==========================================

st.markdown("---")
st.subheader("📆 Yearly Exchange Rate Analysis")

yearly_data = filtered_df.copy()

yearly_data["Year"] = yearly_data["date"].dt.year

yearly_analysis = yearly_data.groupby("Year")["rate"].agg(
    Opening_Rate="first",
    Closing_Rate="last",
    Highest_Rate="max",
    Lowest_Rate="min",
    Average_Rate="mean"
).reset_index()

yearly_analysis["Annual Change"] = (
    yearly_analysis["Closing_Rate"] -
    yearly_analysis["Opening_Rate"]
)

yearly_analysis["Annual Change %"] = (
    yearly_analysis["Annual Change"] /
    yearly_analysis["Opening_Rate"]
) * 100

st.markdown("### Yearly Average Exchange Rate")

st.line_chart(
    yearly_analysis.set_index("Year")["Average_Rate"]
)

st.markdown("### Annual Performance Comparison")

st.dataframe(
    yearly_analysis.style.format({
        "Opening_Rate": "{:.2f}",
        "Closing_Rate": "{:.2f}",
        "Highest_Rate": "{:.2f}",
        "Lowest_Rate": "{:.2f}",
        "Average_Rate": "{:.2f}",
        "Annual Change": "{:+.2f}",
        "Annual Change %": "{:+.2f}%"
    }),
    use_container_width=True
)

# ==========================================
# ADVANCED FINANCIAL ANALYSIS
# ==========================================

st.markdown("---")
st.subheader("📊 Advanced Financial Analysis")

advanced_data = filtered_df.copy()

# Calculate Daily Returns
advanced_data["Daily Return"] = (
    advanced_data["rate"].pct_change() * 100
)

# Calculate Daily Volatility (30-day rolling standard deviation)
advanced_data["Rolling Volatility"] = (
    advanced_data["Daily Return"].rolling(window=30).std()
)

# Calculate Annualised Volatility
annualised_volatility = (
    advanced_data["Daily Return"].std() * np.sqrt(252)
)

# Risk Statistics
daily_returns = advanced_data["Daily Return"].dropna()

average_return = daily_returns.mean()
standard_deviation = daily_returns.std()
best_day = daily_returns.max()
worst_day = daily_returns.min()

# Display Financial Metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Annualised Volatility",
        f"{annualised_volatility:.2f}%"
    )

with col2:
    st.metric(
        "Average Daily Return",
        f"{average_return:.4f}%"
    )

with col3:
    st.metric(
        "Daily Standard Deviation",
        f"{standard_deviation:.4f}%"
    )

col4, col5 = st.columns(2)

with col4:
    st.metric(
        "Best Daily Return",
        f"{best_day:+.4f}%"
    )

with col5:
    st.metric(
        "Worst Daily Return",
        f"{worst_day:+.4f}%"
    )

# Daily Returns Chart
st.markdown("### Daily Returns Analysis")

st.line_chart(
    advanced_data.set_index("date")["Daily Return"]
)

# Rolling Volatility Chart
st.markdown("### 30-Day Rolling Volatility")

st.line_chart(
    advanced_data.set_index("date")["Rolling Volatility"]
)

# ==========================================
# HISTORICAL MARKET INSIGHTS
# ==========================================

st.markdown("---")
st.subheader("🌍 Historical Market Insights")

insights_data = yearly_analysis[
    yearly_analysis["Year"].between(
        start_date.year,
        end_date.year
    )
].copy()

# Exclude the current incomplete calendar year
insights_data = insights_data[
    insights_data["Year"] < pd.Timestamp.today().year
].copy()

if not insights_data.empty:

    # Highest depreciation and appreciation
    worst_year = insights_data.loc[
        insights_data["Annual Change %"].idxmax()
    ]

    best_year = insights_data.loc[
        insights_data["Annual Change %"].idxmin()
    ]

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Highest Rupee Depreciation",
            f"{worst_year['Annual Change %']:+.2f}%",
            f"Year: {int(worst_year['Year'])}"
        )

    with col2:
        st.metric(
            "Highest Rupee Appreciation",
            f"{best_year['Annual Change %']:+.2f}%",
            f"Year: {int(best_year['Year'])}"
        )

    # Annual Currency Movement Chart
    st.markdown(f"### Annual {currency} Movement")

    st.bar_chart(
        insights_data.set_index("Year")["Annual Change %"]
    )

    # Historical Performance Table
    st.markdown("### Historical Currency Performance")

    st.dataframe(
        insights_data[
            ["Year", "Annual Change", "Annual Change %"]
        ].style.format({
            "Annual Change": "{:+.2f}",
            "Annual Change %": "{:+.2f}%"
        }),
        use_container_width=True
    )

else:
    st.info("Not enough completed yearly data available.")

# ==========================================
# USD-INR EURO-INR FORECASTING
# ==========================================

st.markdown("---")
st.subheader(f"🔮 {currency} Exchange Rate Forecast")

forecast_data = df[["date", "rate"]].copy()

forecast_data = (
    forecast_data
    .dropna()
    .sort_values("date")
    .drop_duplicates(subset=["date"])
    .reset_index(drop=True)
)

# Recent exchange-rate movements
forecast_data["Lag_1"] = forecast_data["rate"].shift(1)
forecast_data["Lag_5"] = forecast_data["rate"].shift(5)
forecast_data["Lag_10"] = forecast_data["rate"].shift(10)
forecast_data["Lag_20"] = forecast_data["rate"].shift(20)

# Recent market averages
forecast_data["Average_5"] = (
    forecast_data["rate"].shift(1).rolling(5).mean()
)

forecast_data["Average_20"] = (
    forecast_data["rate"].shift(1).rolling(20).mean()
)

# Recent market volatility
forecast_data["Volatility_20"] = (
    forecast_data["rate"].shift(1).rolling(20).std()
)

# Remove rows without enough previous observations
forecast_data = forecast_data.dropna().reset_index(drop=True)

# Keep the latest five years for forecasting
forecast_cutoff = (
    forecast_data["date"].max() - pd.DateOffset(years=5)
)

forecast_data = forecast_data[
    forecast_data["date"] >= forecast_cutoff
].reset_index(drop=True)

# Prepare training data
feature_columns = [
    "Lag_1",
    "Lag_5",
    "Lag_10",
    "Lag_20",
    "Average_5",
    "Average_20",
    "Volatility_20"
]

X = forecast_data[feature_columns]
y = forecast_data["rate"]

# Chronological 80:20 Train-Test Split
split_index = int(len(X) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

split_is_valid = (
    len(X_train) == len(y_train)
    and len(X_test) == len(y_test)
    and len(X_train) > 0
    and len(X_test) > 0
    and forecast_data["date"].iloc[split_index - 1]
    < forecast_data["date"].iloc[split_index]
)

if split_is_valid:
    st.success("Forecast Quality Check: Training and testing periods are correctly separated.")
else:
    st.error("Forecast Quality Check: Train-test split integrity issue detected.")

# Train Random Forest model on first 80%
evaluation_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

evaluation_model.fit(X_train, y_train)

# Test on unseen historical data
test_predictions = evaluation_model.predict(X_test)

# Calculate genuine test errors
mae = mean_absolute_error(
    y_test, test_predictions
)

rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

metrics_valid = (
    np.isfinite(mae)
    and np.isfinite(rmse)
    and mae >= 0
    and rmse >= 0
)

if metrics_valid:
    st.success("Forecast Quality Check: MAE and RMSE values are valid.")
else:
    st.error("Forecast Quality Check: Invalid forecasting evaluation metrics detected.")

# Compare against a simple last-known-rate baseline
baseline_predictions = X_test["Lag_1"]

baseline_mae = mean_absolute_error(
    y_test, baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

# Retrain final Random Forest model using all available data
forecast_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

forecast_model.fit(X, y)

# Record testing period
test_start_date = forecast_data["date"].iloc[split_index]
test_end_date = forecast_data["date"].iloc[-1]

# Generate next 30 weekdays
last_date = forecast_data["date"].max()

future_dates = pd.bdate_range(
    start=last_date + pd.offsets.BDay(1),
    periods=30
)

# Start with the latest historical exchange rates
history = forecast_data["rate"].astype(float).tolist()

future_rates = []

# Predict each future day using previous actual/predicted rates
for future_date in future_dates:

    future_features = pd.DataFrame([{
        "Lag_1": history[-1],
        "Lag_5": history[-5],
        "Lag_10": history[-10],
        "Lag_20": history[-20],
        "Average_5": np.mean(history[-5:]),
        "Average_20": np.mean(history[-20:]),
        "Volatility_20": np.std(history[-20:], ddof=1)
    }], columns=feature_columns)

    predicted_rate = float(
        forecast_model.predict(future_features)[0]
    )

    future_rates.append(predicted_rate)

    # Use this prediction for the next forecast
    history.append(predicted_rate)

# Forecast table
forecast_column = f"Predicted {currency} Rate"

forecast_results = pd.DataFrame({
    "Date": future_dates,
    forecast_column: future_rates
})

# Display forecast performance comparison
st.markdown("### Forecast Model Performance")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Random Forest MAE", f"₹{mae:.4f}")

with col2:
    st.metric("Random Forest RMSE", f"₹{rmse:.4f}")

with col3:
    st.metric("Baseline MAE", f"₹{baseline_mae:.4f}")

with col4:
    st.metric("Baseline RMSE", f"₹{baseline_rmse:.4f}")

# Historical and future chart
historical_chart = forecast_data[
    ["date", "rate"]
].rename(columns={
    "date": "Date",
    "rate": "Historical Rate"
}).set_index("Date")

forecast_chart = forecast_results.rename(
    columns={forecast_column: "Forecast Rate"}
).set_index("Date")

st.markdown("### Historical vs Forecasted Exchange Rate")

combined_chart = historical_chart.join(
    forecast_chart,
    how="outer"
)

st.line_chart(combined_chart)

# Forecast table
st.markdown("### 30-Day Forecast Table")

st.dataframe(
    forecast_results.style.format({
        forecast_column: "₹{:.4f}"
    }),
    use_container_width=True
)

st.caption(
    "Random Forest forecast using historical exchange-rate patterns. "
    "It does not account for economic events, monetary policy "
    "or unexpected market shocks. "
    "MAE and RMSE are calculated using a chronological "
    "80:20 historical train-test split. "
    "The baseline uses the previous available exchange rate."
)

# ==========================================
# ECONOMIC EVENT ANALYSIS
# ==========================================

st.markdown("---")
st.subheader(f"🌐 Economic Events & Their Impact on {currency}")

st.markdown(
    f"Explore important global economic events that influenced "
    f"the Indian Rupee and the {currency} exchange-rate environment."
)

# Historical Economic Events — Dynamic Date Filtering

economic_events = [
    {
        "start": "2000-05-01",
        "end": "2000-07-31",
        "title": "2000 — Higher Imports and Reduced Capital Flows",
        "description": """
**What happened?**

Higher import payments and reduced capital inflows
created pressure on the Indian Rupee.

**Impact on USD-INR:**

The rupee depreciated from approximately ₹43.64
in April 2000 to ₹44.28 on May 25, 2000.

**Source:** Reserve Bank of India.
        """
    },
    {
        "start": "2008-04-01",
        "end": "2009-03-31",
        "title": "2008–09 — Global Financial Crisis",
        "description": """
**What happened?**

The global financial crisis created uncertainty
and significant disruption in international markets.

**Impact on USD-INR:**

Capital outflows and demand for US dollars
contributed to depreciation pressure on the rupee.

**Source:** Reserve Bank of India.
        """
    },
    {
        "start": "2011-01-01",
        "end": "2012-12-31",
        "title": "2011–12 — Eurozone Debt Crisis",
        "description": """
**What happened?**

Sovereign debt problems in parts of Europe
created uncertainty in global financial markets.

**Potential impact on USD-INR:**

Global financial uncertainty and changing
capital flows affected emerging-market currencies.

**Source:** Reserve Bank of India.
        """
    },
    {
        "start": "2013-05-01",
        "end": "2013-08-31",
        "title": "2013 — US Federal Reserve Taper Tantrum",
        "description": """
**What happened?**

Expectations of reduced US monetary stimulus
triggered capital-flow volatility in emerging markets.

**Impact on USD-INR:**

The rupee experienced substantial depreciation
pressure during this period.

**Source:** Reserve Bank of India.
        """
    },
    {
        "start": "2018-01-01",
        "end": "2019-12-31",
        "title": "2018–19 — Emerging-Market Outflows and Trade Tensions",
        "description": """
**What happened?**

Emerging markets faced financial uncertainty
and changing international capital flows.

**Potential impact on USD-INR:**

Global uncertainty and capital-flow changes
contributed to exchange-rate pressure.

**Source:** Reserve Bank of India.
        """
    },
    {
        "start": "2020-02-01",
        "end": "2020-12-31",
        "title": "2020 — COVID-19 Economic Disruption",
        "description": """
**What happened?**

COVID-19 disrupted global economic activity,
international trade and financial markets.

**Impact on USD-INR:**

The pandemic created uncertainty and
depreciation pressure on the Indian Rupee.

**Source:** Reserve Bank of India.
        """
    },
    {
        "start": "2022-02-24",
        "end": "2022-12-31",
        "title": "2022 — Russia–Ukraine Conflict and US Monetary Tightening",
        "description": """
**What happened?**

Geopolitical tensions and tighter US monetary
policy created pressure in international markets.

**Impact on USD-INR:**

The rupee experienced depreciation pressure
against the US dollar.

**Other influencing factors:**

- Crude oil prices
- US dollar strength
- Foreign capital flows
- Interest-rate differences

**Source:** Reserve Bank of India.
        """
    }
]

# Filter events using the Control Panel date selection

matching_events = []

for event in economic_events:

    event_start = pd.to_datetime(event["start"]).date()
    event_end = pd.to_datetime(event["end"]).date()

    if event_start <= end_date and event_end >= start_date:
        matching_events.append(event)

# Display matching historical events

st.markdown(
    f"**Selected analysis period:** "
    f"{start_date.strftime('%d %b %Y')} – "
    f"{end_date.strftime('%d %b %Y')}"
)

if matching_events:

    st.success(
        f"{len(matching_events)} relevant historical "
        f"event(s) found in the selected period."
    )

    for event in matching_events:

        with st.expander(f"📌 {event['title']}"):

            # Show the general historical event context
            event_description = (
                event["description"]
                .split("**Impact on USD-INR:**")[0]
                .split("**Potential impact on USD-INR:**")[0]
            )

            st.markdown(event_description)

            # Get annual data for the selected currency pair
            event_start = pd.to_datetime(event["start"]).date()
            event_end = pd.to_datetime(event["end"]).date()

            event_year_data = yearly_analysis[
                yearly_analysis["Year"].between(
                    event_start.year,
                    event_end.year
                )
            ]

            if not event_year_data.empty:

                average_change = event_year_data[
                    "Annual Change %"
                ].mean()

                st.markdown(
                    f"**{currency} historical movement:**"
                )

                if average_change > 0:
                    st.write(
                        f"{currency.split('–')[0]} strengthened "
                        f"against INR on average across the "
                        f"overlapping calendar years."
                    )

                elif average_change < 0:
                    st.write(
                        f"{currency.split('–')[0]} weakened "
                        f"against INR on average across the "
                        f"overlapping calendar years."
                    )

                else:
                    st.write(
                        "The average annual percentage change "
                        "was approximately zero."
                    )

                st.write(
                    "Annual percentage changes for the "
                    "overlapping calendar years:"
                )

                st.dataframe(
                    event_year_data[
                        ["Year", "Annual Change %"]
                    ].style.format({
                        "Annual Change %": "{:+.2f}%"
                    }),
                    use_container_width=True
                )

            else:
                st.info(
                    "Annual exchange-rate data is unavailable "
                    "for this event period."
                )

else:

    st.info(
        "No documented events from the current "
        "historical event library overlap with "
        "the selected date range."
    )


# Annual Historical Comparison

st.markdown(f"### 📊 Annual {currency} Exchange Rate Impact")

event_years = yearly_analysis[
    yearly_analysis["Year"].between(
        start_date.year,
        end_date.year
    )
].copy()

if not event_years.empty:

    st.markdown("**Annual Exchange Rate Summary**")

    st.dataframe(
        event_years[
            ["Year", "Opening_Rate", "Closing_Rate",
             "Annual Change %"]
        ].style.format({
            "Opening_Rate": "₹{:.2f}",
            "Closing_Rate": "₹{:.2f}",
            "Annual Change %": "{:+.2f}%"
        }),
        use_container_width=True
    )

    st.markdown("**Annual Percentage Change Chart**")

    st.bar_chart(
        event_years.set_index("Year")["Annual Change %"]
    )

else:

    st.info(
        "Historical observations for these years are unavailable."
    )


st.caption(
    "Historical events provide economic context. "
    "The annual exchange-rate movements shown above are "
    "based on the selected currency pair. Annual figures "
    "cover full calendar years and do not establish that "
    "an event alone caused a particular movement."
)

# ==========================================
# PDF FINANCIAL REPORT GENERATOR
# ==========================================

def generate_pdf_report():

    from io import BytesIO
    from xml.sax.saxutils import escape

    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import (
        getSampleStyleSheet,
        ParagraphStyle
    )
    from reportlab.lib.enums import TA_CENTER
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer
    )

    buffer = BytesIO()

    # Selected historical data
    report_df = filtered_df.copy()
    base_currency = currency.split("-")[0]

    # Create PDF document
    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=50,
        bottomMargin=55
    )

    pdf.title = f"{currency} Financial Analysis Report"

    # PDF Styles
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        alignment=TA_CENTER,
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=11,
        alignment=TA_CENTER,
        spaceAfter=20
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=13,
        spaceBefore=15,
        spaceAfter=10,
        keepWithNext=True
    )

    normal_style = ParagraphStyle(
        "ReportText",
        parent=styles["Normal"],
        fontSize=9,
        leading=14,
        spaceAfter=5
    )

    monthly_style = ParagraphStyle(
        "MonthlyText",
        parent=normal_style,
        fontSize=8,
        leading=12
    )

    story = []

    # Report Title
    story.append(
        Paragraph(f"{currency} Financial Analysis", title_style)
    )

    story.append(
        Paragraph("Exchange Rate Analysis Report", subtitle_style)
    )

    story.append(Spacer(1, 10))

    # Report Overview
    story.append(
        Paragraph("Report Overview", heading_style)
    )

    overview = [
        f"Currency Pair: {base_currency} / INR",
        "Analysis: Historical Exchange Rate Trends",
        "Forecasting: Random Forest Regression"
    ]

    for item in overview:
        story.append(Paragraph(item, normal_style))

    # Historical Market Summary
    story.append(
        Paragraph("Historical Market Summary", heading_style)
    )

    if report_df.empty:
        story.append(
            Paragraph(
                "No historical data is available for the selected period.",
                normal_style
            )
        )

    else:

        latest_rate = float(report_df["rate"].iloc[-1])
        first_rate = float(report_df["rate"].iloc[0])

        highest_rate = float(report_df["rate"].max())
        lowest_rate = float(report_df["rate"].min())

        if first_rate != 0:
            overall_change = (
                (latest_rate - first_rate) / first_rate
            ) * 100
        else:
            overall_change = 0

        report_start_date = (
            report_df["date"].iloc[0].strftime("%d %B %Y")
        )

        report_end_date = (
            report_df["date"].iloc[-1].strftime("%d %B %Y")
        )

        summary = [
            f"Latest Available Rate: INR {latest_rate:.2f} per {base_currency}",
            f"Starting Available Rate: INR {first_rate:.2f} per {base_currency}",
            f"Total Historical Observations: {len(report_df)}"
        ]

        for item in summary:
            story.append(Paragraph(item, normal_style))

        # Key Market Indicators
        story.append(
            Paragraph("Key Market Indicators", heading_style)
        )

        indicators = [
            f"Highest Recorded Rate: INR {highest_rate:.2f}",
            f"Lowest Recorded Rate: INR {lowest_rate:.2f}",
            f"Long-Term Exchange Rate Change: {overall_change:+.2f}%",
            "Analysis Period: Selected historical observations"
        ]

        for item in indicators:
            story.append(Paragraph(item, normal_style))

        # Market Interpretation
        story.append(
            Paragraph("Market Interpretation", heading_style)
        )

        if overall_change > 0:
            interpretation = (
                f"The INR depreciated against the {base_currency}"
                " over the observed period."
            )
        elif overall_change < 0:
            interpretation = (
                f"The INR appreciated against the {base_currency}"
                " over the observed period."
            )
        else:
            interpretation = (
                "The exchange rate remained unchanged over "
                "the observed period."
            )

        story.append(
            Paragraph(interpretation, normal_style)
        )

        # Report Coverage
        story.append(
            Paragraph("Report Coverage", heading_style)
        )

        coverage = [
            f"Data Period: {report_start_date} to {report_end_date}",
            "Monthly and yearly exchange rate comparisons",
            "Historical market trends and statistical analysis",
            "Exploratory forecasting using Random Forest Regression"
        ]

        for item in coverage:
            story.append(Paragraph(item, normal_style))

    # Monthly Exchange Rate Analysis
    story.append(
        Paragraph("Monthly Exchange Rate Analysis", heading_style)
    )

    monthly_data = monthly_summary[
        monthly_summary["Month"].between(
            start_date.strftime("%Y-%m"),
            end_date.strftime("%Y-%m")
        )
    ]

    if monthly_data.empty:
        story.append(
            Paragraph(
                "No monthly records available for this period.",
                normal_style
            )
        )

    else:
        for _, row in monthly_data.iterrows():

            line = (
                f"{row['Month']} | "
                f"Open: INR {row['Opening_Rate']:.2f} | "
                f"Close: INR {row['Closing_Rate']:.2f} | "
                f"Average: INR {row['Average_Rate']:.2f}"
            )

            story.append(
                Paragraph(escape(line), monthly_style)
            )

    # Yearly Exchange Rate Analysis
    story.append(
        Paragraph("Yearly Exchange Rate Analysis", heading_style)
    )

    yearly_data = yearly_analysis[
        yearly_analysis["Year"].between(
            start_date.year,
            end_date.year
        )
    ]

    if yearly_data.empty:
        story.append(
            Paragraph(
                "No yearly records available for this period.",
                normal_style
            )
        )

    else:
        for _, row in yearly_data.iterrows():

            line = (
                f"{int(row['Year'])} | "
                f"Open: INR {row['Opening_Rate']:.2f} | "
                f"Close: INR {row['Closing_Rate']:.2f} | "
                f"Average: INR {row['Average_Rate']:.2f} | "
                f"Change: {row['Annual Change %']:+.2f}%"
            )

            story.append(
                Paragraph(escape(line), monthly_style)
            )

    # Methodology
    story.append(
        Paragraph("Methodology", heading_style)
    )

    methodology = [
    "Historical data is analysed using Python, Pandas and NumPy.",
    "Random Forest Regression is used for exploratory exchange-rate forecasting.",
    "Forecast performance is evaluated using a chronological 80:20 train-test split.",
    "MAE and RMSE are calculated on unseen test data.",
    "A last-known-rate baseline is used for comparison."
    ]

    for item in methodology:
        story.append(Paragraph(item, normal_style))

    # Important Disclaimer
    story.append(
        Paragraph("Important Disclaimer", heading_style)
    )

    disclaimers = [
        "Forecasts are estimates, not guaranteed future exchange rates.",
        "This report is for educational and analytical purposes only."
    ]

    for item in disclaimers:
        story.append(Paragraph(item, normal_style))

    # Footer and Page Numbers
    def draw_footer(canvas, document):

        canvas.saveState()

        canvas.setFont("Helvetica", 8)

        canvas.line(
            50, 40,
            A4[0] - 50, 40
        )

        canvas.drawString(
            50, 27,
            f"{currency} Exchange Rate Analysis Dashboard"
        )

        canvas.drawRightString(
            A4[0] - 50, 27,
            f"Page {document.page}"
        )

        canvas.restoreState()

    # Generate PDF with automatic page management
    pdf.build(
        story,
        onFirstPage=draw_footer,
        onLaterPages=draw_footer
    )

    buffer.seek(0)

    return buffer

# ==========================================
# HISTORICAL TREND
# ==========================================

st.markdown("## 📈 Exchange Rate Movement")

chart_type = st.radio(
    "Chart display",
    ["Daily Rate", "30-Day Moving Average"],
    horizontal=True
)

chart_df = filtered_df.copy()

chart_df["30-Day Average"] = (
    chart_df["rate"].rolling(30).mean()
)

if chart_type == "Daily Rate":

    chart = alt.Chart(chart_df).mark_line(
        color="#38BDF8",
        strokeWidth=2.5
    ).encode(
        x=alt.X(
            "date:T",
            title="Date",
            axis=alt.Axis(
                labelColor="#FFFFFF",
                titleColor="#FFFFFF",
                gridColor="#334155"
            )
        ),
        y=alt.Y(
            "rate:Q",
            title="Exchange Rate (INR)",
            axis=alt.Axis(
                labelColor="#FFFFFF",
                titleColor="#FFFFFF",
                gridColor="#334155"
            )
        ),
        tooltip=["date:T", "rate:Q"]
    )

else:

    chart_data = chart_df.melt(
        id_vars=["date"],
        value_vars=["rate", "30-Day Average"],
        var_name="Series",
        value_name="Rate"
    )

    chart = alt.Chart(chart_data).mark_line(
        strokeWidth=2.5
    ).encode(
        x=alt.X(
            "date:T",
            title="Date",
            axis=alt.Axis(
                labelColor="#FFFFFF",
                titleColor="#FFFFFF",
                gridColor="#334155"
            )
        ),
        y=alt.Y(
            "Rate:Q",
            title="Exchange Rate (INR)",
            axis=alt.Axis(
                labelColor="#FFFFFF",
                titleColor="#FFFFFF",
                gridColor="#334155"
            )
        ),
        color=alt.Color(
            "Series:N",
            scale=alt.Scale(
                range=["#38BDF8", "#FBBF24"]
            ),
            legend=alt.Legend(
                labelColor="#FFFFFF",
                titleColor="#FFFFFF"
            )
        ),
        tooltip=["date:T", "Series:N", "Rate:Q"]
    )

chart = chart.properties(
    height=400,
    background="#0F172A"
).configure_view(
    strokeOpacity=0
).configure_axis(
    domainColor="#64748B",
    tickColor="#64748B"
)

st.altair_chart(chart, use_container_width=True)

# ==========================================
# PERFORMANCE ANALYSIS
# ==========================================

st.divider()

st.markdown("## 📉 Performance Analysis")

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Period Change",
        f"{period_change:+.2f}%"
    )

    base_currency = currency.split("–")[0]

    if period_change > 0:
        message = f"{base_currency} strengthened against INR over this period."
        bg = "#123D32"
    elif period_change < 0:
        message = f"{base_currency} weakened against INR over this period."
        bg = "#542525"
    else:
        message = "No net exchange-rate change."
        bg = "#172554"

    st.markdown(
        f"""
        <div style="
            background-color: {bg};
            color: #FFFFFF;
            padding: 18px;
            border-radius: 10px;
            border: 1px solid #64748B;
            font-size: 15px;
            font-weight: 600;
        ">
            {message}
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:

    st.metric(
        "Annualised Historical Volatility",
        f"{volatility:.2f}%"
    )

    st.caption(
        "Calculated from daily percentage changes using "
        "252 trading days per year."
    )

# ==========================================
# HISTORICAL DATA
# ==========================================

st.divider()

st.markdown("## 📋 Historical Data")

display_df = filtered_df.copy()

duplicate_dates = df["date"].duplicated().sum()

dates_sorted = df["date"].is_monotonic_increasing

invalid_rates = (df["rate"] <= 0).sum()

daily_changes = df.sort_values("date")["rate"].pct_change().abs() * 100

large_changes = (daily_changes > 5).sum()

missing_values = df[["date", "rate"]].isna().sum().sum()

quality_issues = []

if not dates_sorted:
    quality_issues.append("Historical dates are not in chronological order.")

if large_changes > 0:
    quality_issues.append(
        f"{large_changes} unusually large daily exchange-rate changes found."
    )

if invalid_rates > 0:
    quality_issues.append(f"{invalid_rates} invalid exchange rates found.")

if missing_values > 0:
    quality_issues.append(f"{missing_values} missing dates or exchange rates found.")

if duplicate_dates > 0:
    quality_issues.append(f"{duplicate_dates} duplicate dates found.")

if quality_issues:
    st.warning(
        "Data Quality Check: Review recommended.\n\n"
        + "\n".join(f"- {issue}" for issue in quality_issues)
    )
else:
    st.success(
        "Data Quality Check: Passed — No duplicate dates, "
        "invalid exchange rates, missing values, chronological "
        "date issues, or unusually large daily changes detected."
    )

display_df["date"] = (
    display_df["date"].dt.strftime("%d-%m-%Y")
)

display_df = display_df.rename(
    columns={
        "date": "Date",
        "rate": f"{currency.split('-')[0]} / INR"
    }
)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)

# ==========================================
# DOWNLOAD
# ==========================================

base_currency = currency.split("–")[0]

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇️ Download Historical Data",
    csv,
    f"{base_currency}_INR_Historical_Data.csv",
    "text/csv"
)

# PDF Financial Report Download

pdf_report = generate_pdf_report()

st.download_button(
    label="📄 Download Financial Analysis Report (PDF)",
    data=pdf_report,
    file_name=f"{base_currency}_INR_Financial_Analysis_Report.pdf",
    mime="application/pdf",
    use_container_width=True
)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    f"{currency} FINANCIAL ANALYTICS | Developed using Python & Streamlit"
)

st.caption(
    "Data: ECB reference rates via Frankfurter API. "
    "For educational and analytical purposes only."
)
