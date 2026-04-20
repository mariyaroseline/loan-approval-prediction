import streamlit as st
import joblib
import numpy as np

# Page config
st.set_page_config(page_title="Loan AI Dashboard", layout="wide", page_icon="🏦")

# Load model
model = joblib.load("models/loan_model.pkl")

# Glass UI styling
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #1f2937, #111827);
    color: white;
}
.glass {
    background: rgba(255, 255, 255, 0.08);
    padding: 20px;
    border-radius: 15px;
    backdrop-filter: blur(12px);
    box-shadow: 0 4px 30px rgba(0,0,0,0.3);
}
.result-box {
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    animation: fadeIn 0.6s ease-in-out;
}
.approved {
    background: rgba(16,185,129,0.2);
    color: #34d399;
}
.rejected {
    background: rgba(239,68,68,0.2);
    color: #f87171;
}
@keyframes fadeIn {
    from {opacity: 0; transform: translateY(10px);}
    to {opacity: 1; transform: translateY(0);}
}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Prediction", "Insights", "Visualizations"])

st.sidebar.markdown("---")
st.sidebar.info("Loan Approval ML Dashboard")

# Header
st.title("🏦 Loan Approval AI Dashboard")

#  PAGE 1: PREDICTION 
if page == "Prediction":

    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Applicant Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        dependents = st.slider("Dependents", 0, 5, 1)
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["Yes", "No"])

    with col2:
        income = st.number_input("Annual Income", min_value=0, step=10000)
        loan_amount = st.number_input("Loan Amount", min_value=0, step=10000)
        loan_term = st.slider("Loan Term (months)", 1, 30, 12)

    with col3:
        cibil = st.slider("CIBIL Score", 300, 900, 650)
        assets = st.number_input("Total Assets", min_value=0, step=10000)

    education = 1 if education == "Graduate" else 0
    self_employed = 1 if self_employed == "Yes" else 0

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")

    if st.button("Predict"):

        features = np.array([[dependents, education, self_employed,
                              income, loan_amount, loan_term,
                              cibil, assets]])

        pred = model.predict(features)[0]
        prob = model.predict_proba(features)[0][1]

        if pred == 1:
            st.markdown(f"""
            <div class="result-box approved">
            ✅ Loan Approved<br><br>Confidence: {prob:.2f}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-box rejected">
            ❌ Loan Rejected<br><br>Confidence: {1 - prob:.2f}
            </div>
            """, unsafe_allow_html=True)

# PAGE 2: INSIGHTS 
elif page == "Insights":

    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Key Insights")

    col1, col2, col3 = st.columns(3)

    col1.metric("Top Factor", "CIBIL Score")
    col2.metric("High Impact", "Loan Amount")
    col3.metric("Support Factor", "Assets")

    st.markdown("""
    - High CIBIL score strongly increases approval chances  
    - Higher loan amount slightly reduces approval probability  
    - Assets and income positively influence approval  
    - Dependents and employment have moderate impact  
    """)

    st.markdown("</div>", unsafe_allow_html=True)

 # PAGE 3: VISUALIZATIONSelif page == "Visualizations":

    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Data Visualizations")

    col1, col2 = st.columns(2)

    with col1:
        st.image("outputs/plots/loan_status_distribution.png")
        st.image("outputs/plots/income_vs_status.png")

    with col2:
        st.image("outputs/plots/cibil_vs_status.png")
        st.image("outputs/plots/correlation_heatmap.png")

    st.markdown("</div>", unsafe_allow_html=True)   

# Footer
st.markdown("---")
st.markdown("Built with Logistic Regression • Streamlit SaaS Dashboard")