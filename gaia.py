import streamlit as st
import pandas as pd
import requests
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta
import numpy as np
import os 
import plotly.express as px 

# --- Configuration & Styling (Lines 1-6) ---
st.set_page_config(layout="wide")
API_KEY = "5231765b17813fa980ba3126009c5d3988a5f7a7" 
st.markdown("""<style>h1, h2 {color: #556B2F;} body {background-color: white;}</style>""", unsafe_allow_html=True)
st.title("GAIA: Live Bangalore AQI & 7-Day Forecast")
WAQI_URL = "https://api.waqi.info/map/bounds/?latlng={}&token={}"
DATA_FILE = "aqi_data.csv"

# --- Data Loading (Hyper-Robust for external CSV) (Lines 8-22) ---
@st.cache_data(ttl=3600)
def load_data():
    """Loads external CSV with explicit column handling for max safety."""
    if not os.path.exists(DATA_FILE):
        st.error(f"FATAL: {DATA_FILE} not found. Please create it."); return pd.DataFrame()
    try:
        cols = ['date', 'pm25', 'pm10', 'o3', 'no2', 'so2', 'co']
        df = pd.read_csv(DATA_FILE, na_values=['', ' ', 'NA'], on_bad_lines='skip', 
                         skipinitialspace=True, header=0, names=cols)
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        for col in cols[1:]: df[col] = pd.to_numeric(df[col], errors='coerce')
        return df.sort_values('date').dropna(subset=['date', 'pm25']).reset_index(drop=True)
    except Exception as e:
        st.error(f"Data loading failed: {e}. Check CSV format."); return pd.DataFrame()

data_hist = load_data()

# --- WAQI API Function (Lines 24-40) ---
@st.cache_data(ttl=300)
def get_live_aqi():
    """Fetches live AQI data for Bangalore bounding box (12.8,77.4,13.1,77.7)."""
    latlng_box = "12.8,77.4,13.1,77.7" 
    url = WAQI_URL.format(latlng_box, API_KEY)
    try:
        response = requests.get(url, timeout=10); response.raise_for_status()
        data = response.json()
        if data['status'] != 'ok': return None
        stations = data['data']
        df = pd.DataFrame([{'lat': s['lat'], 'lon': s['lon'], 'AQI': s.get('aqi', 0), 'Station': s['station']['name']} for s in stations])
        df.rename(columns={'lat': 'latitude', 'lon': 'longitude'}, inplace=True)
        df['AQI'] = pd.to_numeric(df['AQI'], errors='coerce').fillna(0).astype(int)
        return df[df['AQI'] > 0]
    except Exception as e:
        st.error(f"⚠️ Live AQI Failed: {e}. Check API Key."); return None

# --- Regression Model (Lines 42-69) ---
def train_and_predict(df_hist):
    """Trains LR model with Lag feature for stability and performs iterative 7-day forecast."""
    df = df_hist.copy(); df['pm25_lag1'] = df['pm25'].shift(1); df.dropna(subset=['pm25_lag1'], inplace=True)
    if df.shape[0] < 7: st.warning("Not enough clean data for training."); return pd.DataFrame()
    df['Day_of_Year'] = df['date'].dt.dayofyear
    
    features = ['Day_of_Year', 'pm10', 'o3', 'no2', 'so2', 'co', 'pm25_lag1']
    available_features = [f for f in features if f in df.columns]
    X = df[available_features].fillna(df[available_features].mean()); y = df['pm25']
    model = LinearRegression().fit(X, y)
    
    # Iterative Forecast
    future_dates = [datetime.today() + timedelta(days=i) for i in range(1, 8)]; forecasts = []
    last_pm25 = df.iloc[-1]['pm25']
    last_row = df.iloc[-1]
    
    for date in future_dates:
        input_data = {'Day_of_Year': date.timetuple().tm_yday, 'pm25_lag1': last_pm25}
        for col in ['pm10', 'o3', 'no2', 'so2', 'co']: input_data[col] = last_row[col] if col in last_row and not np.isnan(last_row[col]) else X[col].mean()
            
        future_X = pd.DataFrame([input_data])
        prediction = model.predict(future_X[available_features].fillna(0).clip(lower=0))[0].round(0).astype(int)
        
        forecasts.append({'date': date, 'Predicted PM2.5 AQI': prediction})
        last_pm25 = prediction
        
    return pd.DataFrame(forecasts)[['date', 'Predicted PM2.5 AQI']]

# --- Streamlit Layout & Main Logic (Lines 71-100) ---
col1, col2 = st.columns(2)

with col1:
    st.header("1. Live AQI Map (Bangalore)")
    aqi_df = get_live_aqi()
    if aqi_df is not None and not aqi_df.empty:
        # MAP FIX: Using Plotly for interactivity
        fig = px.scatter_mapbox(aqi_df, lat="latitude", lon="longitude", color="AQI", 
                                color_continuous_scale=px.colors.sequential.Sunsetdark, 
                                size="AQI", hover_name="Station", hover_data={"AQI": True},
                                zoom=10, height=500)
        fig.update_layout(mapbox_style="open-street-map", margin={"r":0,"t":0,"l":0,"b":0})
        st.plotly_chart(fig, use_container_width=True) # Plotly map for interactivity

        st.markdown(f"**Average Live AQI (PM2.5):** <span style='color:lightgreen;'>**{aqi_df['AQI'].mean():.0f}**</span>", unsafe_allow_html=True)
        st.dataframe(aqi_df[['Station', 'AQI']], width='stretch', hide_index=True) 
    else: st.warning("No live AQI station data available or API call failed.")

with col2:
    st.header("2. 7-Day AQI (PM2.5) Forecast")
    if not data_hist.empty:
        df_forecast = train_and_predict(data_hist)
        if not df_forecast.empty:
            df_forecast['Date'] = df_forecast['date'].dt.strftime('%Y-%m-%d')
            
            st.line_chart(df_forecast.set_index('date')['Predicted PM2.5 AQI'], height=300) 
            max_pred = df_forecast['Predicted PM2.5 AQI'].max()
            max_date = df_forecast.loc[df_forecast['Predicted PM2.5 AQI'].idxmax(), 'Date']
            st.metric(label=f"Predicted Highest PM2.5 AQI (on {max_date})", value=max_pred, delta_color="off")
            st.dataframe(df_forecast[['Date', 'Predicted PM2.5 AQI']], width='stretch', hide_index=True)
        else: st.info("Insufficient clean historical data for a 7-day forecast.")
    else: st.info("Historical data (aqi_data.csv) is required.")