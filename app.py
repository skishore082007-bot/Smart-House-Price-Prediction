
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("house_price_model.pkl")

model = load_model()

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #f1f4f9;
}

/* Main Content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar Background */
[data-testid="stSidebar"] {
    background-color: #15191f !important;
}

/* Sidebar Text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: white !important;
}

/* Sidebar Info Box */
[data-testid="stSidebar"] .stAlert {
    background-color: #1c3554 !important;
    color: white !important;
}

/* Property Details Heading */
.property-heading {
    background-color: #111820;
    color: white;
    padding: 25px;
    border-radius: 12px;
    font-size: 30px;
    font-weight: bold;
    margin-bottom: 25px;
}

/* Input Labels */
.stApp label {
    color: #111820 !important;
    font-weight: 600;
}

/* Number Input Background */
div[data-baseweb="input"] > div {
    background-color: #111820 !important;
    border: 1px solid #303943 !important;
    border-radius: 8px !important;
}

/* Number Input Text */
div[data-baseweb="input"] input {
    color: white !important;
    background-color: #111820 !important;
}

/* Selectbox Background */
div[data-baseweb="select"] > div {
    background-color: #111820 !important;
    border: 1px solid #303943 !important;
    border-radius: 8px !important;
}

/* Selectbox Text */
div[data-baseweb="select"] span {
    color: white !important;
}

/* Dropdown Arrow */
div[data-baseweb="select"] svg {
    fill: white !important;
}

/* Prediction Button */
.stButton > button {
    background-color: #102e57 !important;
    color: white !important;
    border-radius: 10px !important;
    padding: 12px 25px !important;
    font-size: 18px !important;
    font-weight: bold !important;
    border: none !important;
}

/* Button Hover */
.stButton > button:hover {
    background-color: #1d497d !important;
    color: white !important;
}

/* Success Message */
div[data-testid="stAlert"] {
    background-color: #073522;
    color: #4ade80;
    border-radius: 10px;
}

/* Estimated Value Box */
.estimated-box {
    background-color: #111820;
    padding: 30px;
    border-radius: 12px;
    margin-top: 20px;
    border: 1px solid #303943;
}

/* Estimated Value Heading */
.estimated-title {
    color: white;
    font-size: 30px;
    font-weight: bold;
    margin-bottom: 10px;
}

/* Estimated Price */
.estimated-price {
    color: #4ade80;
    font-size: 45px;
    font-weight: bold;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b;
    font-size: 15px;
    margin-top: 35px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🏠 About Project")

    st.write("""
    This application predicts house prices
    using a trained Machine Learning model.
    """)

    st.markdown("### Technology Used")

    st.markdown("""
    - Python
    - Pandas
    - Scikit-learn
    - Linear Regression
    - Streamlit
    """)

    st.info("Developed as a Machine Learning Project")

# ==========================================
# MAIN HEADING
# ==========================================

st.markdown("""
<div class="property-heading">
🏠 Enter the Property Details
</div>
""", unsafe_allow_html=True)

# ==========================================
# PROPERTY INPUTS
# ==========================================

col1, col2 = st.columns(2)

with col1:

    area = st.number_input(
        "Area (sq ft)",
        min_value=500,
        max_value=10000,
        value=2000
    )

    bedrooms = st.selectbox(
        "Bedrooms",
        [1, 2, 3, 4, 5, 6]
    )

    bathrooms = st.selectbox(
        "Bathrooms",
        [1, 2, 3, 4]
    )

    stories = st.selectbox(
        "Stories",
        [1, 2, 3, 4]
    )

with col2:

    mainroad = st.selectbox(
        "Main Road",
        ["yes", "no"]
    )

    guestroom = st.selectbox(
        "Guest Room",
        ["yes", "no"]
    )

    basement = st.selectbox(
        "Basement",
        ["yes", "no"]
    )

    hotwaterheating = st.selectbox(
        "Hot Water Heating",
        ["yes", "no"]
    )

    airconditioning = st.selectbox(
        "Air Conditioning",
        ["yes", "no"]
    )

    parking = st.selectbox(
        "Parking",
        [0, 1, 2, 3]
    )

    prefarea = st.selectbox(
        "Preferred Area",
        ["yes", "no"]
    )

    furnishingstatus = st.selectbox(
        "Furnishing Status",
        ["furnished", "semi-furnished", "unfurnished"]
    )

# ==========================================
# SEPARATOR
# ==========================================

st.markdown("---")

# ==========================================
# PREDICTION
# ==========================================

if st.button("🔍 Predict House Price"):

    input_data = pd.DataFrame({
        "area": [area],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "stories": [stories],
        "mainroad": [mainroad],
        "guestroom": [guestroom],
        "basement": [basement],
        "hotwaterheating": [hotwaterheating],
        "airconditioning": [airconditioning],
        "parking": [parking],
        "prefarea": [prefarea],
        "furnishingstatus": [furnishingstatus]
    })

    # Convert categorical values into dummy variables
    input_data = pd.get_dummies(
        input_data,
        drop_first=True
    )

    # Match training feature columns
    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # Predict House Price
    prediction = model.predict(input_data)[0]

    # Success Message
    st.success("Prediction Completed Successfully!")

    # Estimated Value Box
    st.markdown(f"""
    <div class="estimated-box">
        <div class="estimated-title">
            🏠 Estimated Value:
        </div>
        <div class="estimated-price">
            ₹ {prediction:,.0f}
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
Developed using Python, Machine Learning and Streamlit
<br><br>
🏠 Smart House Price Prediction System
</div>
""", unsafe_allow_html=True)