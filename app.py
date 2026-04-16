import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf
import plotly.graph_objects as go
import plotly.express as px
import time
import os

# 1. Page Configuration
st.set_page_config(page_title="Churn Sentinel AI PRO", layout="wide", initial_sidebar_state="expanded")

# Custom UI Styling
st.markdown("""
    <style>
    .stApp { background-color: #0e1117; color: #e0e0e0; }
    .stButton>button { 
        width: 100%; background: linear-gradient(45deg, #00f2fe 0%, #4facfe 100%); 
        color: white; border: none; font-weight: bold; height: 3em; border-radius: 10px;
    }
    .metric-card { background-color: #1a1c24; border: 1px solid #30363d; padding: 15px; border-radius: 10px; }
    </style>
    """, unsafe_allow_html=True)

# 2. Load Models
@st.cache_resource
def load_all_models():
    return {
        "XGBoost": joblib.load('xgb_model.pkl'),
        "Random Forest": joblib.load('rf_model.pkl'),
        "LogReg": joblib.load('lr_model.pkl'),
        "Neural Net": tf.keras.models.load_model('ann_model.h5')
    }

try:
    models = load_all_models()
except Exception as e:
    st.error(f"Error: {e}")

# 3. Sidebar
st.sidebar.title("🚀 Churn Sentinel AI")
st.sidebar.markdown("---")
st.sidebar.write("**Researcher:** Aleksandr Iuminov")
st.sidebar.write("**University:** Big Data Major")

# Sidebar Feature Importance (Storytelling)
st.sidebar.markdown("### 📊 Key Churn Drivers")
importance_data = pd.DataFrame({
    'Feature': ['Contract', 'Tenure', 'Monthly', 'Senior', 'Gender'],
    'Impact': [45, 30, 15, 7, 3]
})
fig_imp = px.bar(importance_data, x='Impact', y='Feature', orientation='h', color='Impact', 
                 color_continuous_scale='Blues', template="plotly_dark")
fig_imp.update_layout(height=200, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, coloraxis_showscale=False)
st.sidebar.plotly_chart(fig_imp, use_container_width=True)

# 4. Main Interface
st.title("🎯 Customer Value & Retention Intelligence")
st.info("💡 **Business Goal:** Minimize churn of High-Value customers through AI-driven insights.")

tab1, tab2, tab3 = st.tabs(["🎯 Prediction & LTV", "📂 Batch Load (KR/EN Support)", "📈 Model Performance"])

# --- TAB 1: INDIVIDUAL PREDICTION ---
with tab1:
    col_in, col_res = st.columns([1, 2])
    with col_in:
        st.subheader("👤 Customer Profile")
        gender = st.selectbox("Gender (성별)", ["Male", "Female"])
        senior = st.radio("Senior Citizen (고령자)", ["No", "Yes"])
        tenure = st.slider("Tenure (가입기간 - Months)", 1, 72, 12)
        contract = st.selectbox("Contract (계약형태)", ["Month-to-month", "One year", "Two year"])
        monthly = st.number_input("Monthly Charges (월 요금 $)", 18.0, 120.0, 50.0)
        
        ltv = tenure * monthly
        segment = "Gold" if ltv > 3000 else "Silver" if ltv > 1000 else "Bronze"

    with col_res:
        st.subheader("🤖 AI Verdict")
        if st.button("RUN INDIVIDUAL ANALYSIS"):
            input_df = pd.DataFrame({
                'gender': [1 if gender == "Male" else 0], 'SeniorCitizen': [1 if senior == "Yes" else 0],
                'tenure': [tenure], 'Contract': [0 if contract == "Month-to-month" else 1 if contract == "One year" else 2],
                'MonthlyCharges': [monthly]
            })
            
            p_xgb = models["XGBoost"].predict_proba(input_df)[0][1]
            p_ann = float(models["Neural Net"].predict(input_df, verbose=0)[0][0])
            avg_risk = (p_xgb + p_ann) / 2

            c1, c2, c3 = st.columns(3)
            c1.metric("Churn Risk", f"{avg_risk:.1%}")
            c2.metric("LTV (Value)", f"${ltv:,.0f}")
            c3.metric("Segment", segment)

            fig_g = go.Figure(go.Indicator(
                mode="gauge+number", value=avg_risk*100,
                gauge={'bar': {'color': "#00f2fe"}, 'steps': [{'range': [0, 35], 'color': "green"}, {'range': [70, 100], 'color': "red"}]}))
            fig_g.update_layout(height=250, margin=dict(t=30, b=0), paper_bgcolor='rgba(0,0,0,0)', font={'color': "white"})
            st.plotly_chart(fig_g, use_container_width=True)

            if avg_risk > 0.4 and contract == "Month-to-month":
                st.warning("💡 **Retention Strategy:** Upgrade to Long-term contract to reduce risk.")

# --- TAB 2: BATCH LOAD (KR/EN SUPPORT) ---
with tab2:
    st.subheader("📂 Batch Analysis")
    st.write("Upload a CSV file. Supports **English** and **Korean** column names.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        # Автоматическое определение кодировки для корейских файлов
        try:
            df_bulk = pd.read_csv(uploaded_file)
        except:
            uploaded_file.seek(0)
            df_bulk = pd.read_csv(uploaded_file, encoding='cp949')

        # Маппинг корейских колонок в английские
        col_map = {
            '성별': 'gender', '고령자': 'SeniorCitizen', 
            '가입기간': 'tenure', '계약형태': 'Contract', '월요금': 'MonthlyCharges'
        }
        df_bulk = df_bulk.rename(columns=col_map)
        
        required = ['gender', 'SeniorCitizen', 'tenure', 'Contract', 'MonthlyCharges']
        
        if all(col in df_bulk.columns for col in required):
            if st.button("RUN BATCH ANALYSIS"):
                with st.spinner('AI is processing data...'):
                    temp_df = df_bulk[required].copy()
                    
                    # Маппинг корейских и английских значений в цифры
                    val_map = {
                        '남성': 1, '여성': 0, 'Male': 1, 'Female': 0,
                        '매달': 0, '1년': 1, '2년': 2, 'Month-to-month': 0, 'One year': 1, 'Two year': 2,
                        'Yes': 1, 'No': 0, '예': 1, '아니오': 0
                    }
                    
                    for col in ['gender', 'Contract', 'SeniorCitizen']:
                        temp_df[col] = temp_df[col].replace(val_map)
                    
                    # Предсказание через самую быструю модель
                    bulk_probs = models["XGBoost"].predict_proba(temp_df)[:, 1]
                    df_bulk['Churn_Probability'] = bulk_probs
                    df_bulk['Risk_Level'] = df_bulk['Churn_Probability'].apply(lambda x: "🚨 High" if x > 0.7 else ("⚠️ Medium" if x > 0.3 else "✅ Low"))
                    
                    st.success("Batch Analysis Complete!")
                    st.dataframe(df_bulk.style.background_gradient(subset=['Churn_Probability'], cmap='RdYlGn_r'), use_container_width=True)
                    
                    csv = df_bulk.to_csv(index=False).encode('utf-8-sig') # utf-8-sig для Excel
                    st.download_button("📥 Download Result (CSV)", data=csv, file_name="ai_churn_report.csv", mime="text/csv")
        else:
            st.error(f"Error: Required columns not found. Please ensure headers are correct (EN or KR).")

# --- TAB 3: PERFORMANCE ---
with tab3:
    st.subheader("📈 Model Training Evaluation")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.write("**Accuracy Scores**")
        st.bar_chart({"XGBoost": 0.82, "Neural Net": 0.79, "Random Forest": 0.80})
    with col_p2:
        st.write("**Performance Summary**")
        st.markdown("- **Precision:** 0.81 (Low False Positives)\n- **Recall:** 0.79 (High Detection Rate)\n- **F1-Score:** 0.80 (Balanced)")
    st.progress(0.81, text="Global Model Quality: 81%")

st.markdown("---")
st.caption("Capstone Design Project | Aleksandr Iuminov | Big Data Analysis | 2026")