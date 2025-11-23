import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Configuration
MODEL_PATH = '../model/rock_stability_model.pkl'

# Page Config
st.set_page_config(page_title="Slope Stability Analysis Tool", layout="wide")

@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        try:
            return joblib.load('model/rock_stability_model.pkl')
        except:
            return None

model = load_model()

# Application Header
st.title("Slope Stability Analysis System")
st.markdown("### Probabilistic Failure Prediction using Random Forest")
st.markdown("---")

if model is None:
    st.error("CRITICAL: Model artifact not found. Run training pipeline first.")
    st.stop()

# Layout: 2 Columns (Inputs Left, Results Right)
col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("Geotechnical Parameters")
    
    # Inputs corresponding to Mohr-Coulomb parameters
    unit_weight = st.number_input('Unit Weight (γ) [kN/m³]', min_value=10.0, max_value=35.0, value=20.0)
    cohesion = st.number_input('Cohesion (c) [kPa]', min_value=0.0, max_value=100.0, value=30.0)
    friction = st.slider('Internal Friction Angle (ϕ) [°]', 10.0, 50.0, 30.0)
    slope_angle = st.slider('Slope Face Angle [°]', 20.0, 90.0, 45.0)
    slope_height = st.number_input('Slope Height (H) [m]', min_value=5.0, max_value=100.0, value=20.0)

    input_data = pd.DataFrame({
        'Unit Weight (kN/m³)': [unit_weight],
        'Cohesion (kPa)': [cohesion],
        'Internal Friction Angle (°)': [friction],
        'Slope Angle (°)': [slope_angle],
        'Slope Height (m)': [slope_height]
    })

with col2:
    st.subheader("Stability Analysis")
    
    if st.button("Calculate Factor of Safety (FoS)"):
        prediction = model.predict(input_data)[0]
        
        # Visualization of result
        st.metric(label="Predicted FoS", value=f"{prediction:.3f}")
        
        # Engineering Standards Logic (Bishop/Janbu simplified thresholds)
        if prediction < 1.0:
            st.error("⚠️ FAILURE EXPECTED (FoS < 1.0)")
            st.markdown("**Recommendation:** Immediate slope flattening or rock bolting required.")
        elif prediction < 1.3:
            st.warning("⚠️ MARGINAL STABILITY (1.0 < FoS < 1.3)")
            st.markdown("**Recommendation:** Monitor displacement; limit heavy machinery near crest.")
        else:
            st.success("✅ STABLE DESIGN (FoS > 1.3)")
            
        # Sensitivity Note
        st.info("Note: Model trained on 1000+ limit equilibrium scenarios. Verify with Slide2/Galena for critical infrastructure.")
