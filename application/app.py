import streamlit as st
import sys
import os

# --- PATH SETUP ---
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(root_dir)

from steps.model_inference import VolatilityPredictor

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Crypto Volatility Predictor",
    page_icon="⚡",
    layout="wide"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; max_width: 1400px; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        padding: 2rem;
        background-color: #f8f9fa;
        border-radius: 10px;
    }
    .stNumberInput label { font-size: 1.10rem !important; font-weight: 600 !important; color: #31333F !important; }
    .stButton button {
        height: 4rem !important; font-size: 1.25rem !important; margin-top: 1rem !important; font-weight: bold !important;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL ---
@st.cache_resource
def get_predictor():
    models_path = os.path.join(root_dir, 'models')
    history_path = os.path.join(root_dir, 'data', 'dataset.csv')
    return VolatilityPredictor(model_dir=models_path, history_path=history_path)

try:
    predictor = get_predictor()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# --- UI HEADER ---
st.title("⚡ Crypto Volatility Forecaster")
st.markdown("### Predict next-day market volatility using Raw Market Data.")
st.markdown("---")

# --- MAIN INPUT CONTAINER ---
c_left, c_center, c_right = st.columns([1, 10, 1]) 

with c_center:
    with st.container(border=True):
        st.subheader("📊 Enter Raw Market Data")
        st.write("Provide the daily OHLCV data to generate a forecast.")
        st.caption("Indicators are computed using the selected asset's history from data/dataset.csv.")
        crypto_options = predictor.list_crypto_names()
        
        st.markdown('<div style="height: 20px;"></div>', unsafe_allow_html=True)
        
        with st.form("prediction_form"):
            if crypto_options:
                crypto_name = st.selectbox("Crypto Asset", crypto_options, index=0)
                st.markdown('<div style="height: 20px;"></div>', unsafe_allow_html=True)
            else:
                crypto_name = ""
                st.warning("No historical data available; cannot compute indicators.")
            col1, col2, col3 = st.columns(3, gap="large")
            
            with col1:
                open_price = st.number_input("Open Price ($)", value=19500.0, step=10.0)
                st.markdown('<div style="height: 30px;"></div>', unsafe_allow_html=True)
                close_price = st.number_input("Close Price ($)", value=20000.0, step=10.0)
                
            with col2:
                high_price = st.number_input("High Price ($)", value=20500.0, step=10.0)
                st.markdown('<div style="height: 30px;"></div>', unsafe_allow_html=True)
                low_price = st.number_input("Low Price ($)", value=19000.0, step=10.0)
                
            with col3:
                volume = st.number_input("Volume ($)", value=1_000_000.0, step=10000.0)
                st.markdown('<div style="height: 30px;"></div>', unsafe_allow_html=True)
                mkt_cap = st.number_input("Market Cap ($)", value=10_000_000.0, step=100000.0)

            st.markdown('<div style="height: 40px;"></div>', unsafe_allow_html=True)
            submit = st.form_submit_button("🚀 Run Prediction", use_container_width=True, type="primary")

# --- INFERENCE & INSIGHTS ---
if submit:
    # 1. Validation: Basic Logic Checks
    if low_price > high_price:
        st.error("❌ **Error:** Low Price cannot be higher than High Price.")
    elif open_price < 0 or close_price < 0 or high_price < 0 or low_price < 0:
        st.error("❌ **Error:** Prices cannot be negative.")
    elif not crypto_name:
        st.error("❌ **Error:** Select a crypto asset to use its history.")
    else:
        # 2. Prepare raw inputs for backend preprocessing
        raw_input = {
            'open': open_price,
            'high': high_price,
            'low': low_price,
            'close': close_price,
            'volume': volume,
            'marketCap': mkt_cap
        }
        
        with st.spinner("Calculating indicators & forecasting..."):
            try:
                features = predictor.prepare_features_from_raw(raw_input, crypto_name)
                pred = predictor.predict(features)
            except Exception as e:
                pred = None
                st.error(f"❌ **Feature Engineering Error:** {e}")
        
        if pred is not None:
            st.divider()
            
            # Show the Calculated "Hidden" metrics so the user understands what happened
            with st.expander("🔎 View Calculated Indicators (Backend)"):
                m_col1, m_col2, m_col3 = st.columns(3)
                m_col1.metric("Calculated Returns", f"{features['log_ret']:.4f}")
                m_col2.metric("Rolling Volatility (7d)", f"{features['vol_7d']:.4f}")
                m_col3.metric("Liquidity Ratio", f"{features['liq_ratio']:.4f}")

            res_col1, res_col2 = st.columns([1, 2])
            
            with res_col1:
                st.metric(label="Predicted Next-Day Volatility", value=f"{pred:.5f}")
            
            with res_col2:
                st.subheader("📝 Strategic Insight")
                if pred > 0.06:
                    st.error("⚠️ **High Volatility Detected**")
                    st.write("Risk Level: Critical. Large price swings expected.")
                elif pred < 0.02:
                    st.info("ℹ️ **Low Volatility (Squeeze)**")
                    st.write("Risk Level: Low immediate risk, high breakout potential.")
                else:
                    st.success("✅ **Moderate Volatility**")
                    st.write("Risk Level: Normal / Healthy.")
