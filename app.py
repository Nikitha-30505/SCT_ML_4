import streamlit as st
import joblib
import numpy as np
from PIL import Image

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="Smart Gesture Detection System",
    page_icon="✋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================
# LOAD MODEL
# ==========================

model = joblib.load("model/gesture_model.pkl")

gesture_names = {
    "01_palm": "🖐 Palm",
    "02_l": "✌ L",
    "03_fist": "✊ Fist",
    "04_fist_moved": "👊 Fist Moved",
    "05_thumb": "👍 Thumb",
    "06_index": "☝ Index",
    "07_ok": "👌 OK",
    "08_palm_moved": "🤚 Palm Moved",
    "09_c": "🤏 C",
    "10_down": "👇 Down"
}

# ==========================
# SESSION STATE
# ==========================

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================
# CSS
# ==========================

st.markdown("""
<style>

.stApp{
background: linear-gradient(
135deg,
#0f172a,
#1e293b,
#312e81
);
}

section[data-testid="stSidebar"]{
background: linear-gradient(
180deg,
#111827,
#1e3a8a
);
}

section[data-testid="stSidebar"] *{
color:white !important;
}

h1,h2,h3,h4,h5,h6,p,label{
color:white !important;
}

.hero{
background: linear-gradient(
135deg,
#ff0080,
#7c3aed,
#00c2ff
);

padding:70px;
border-radius:30px;
text-align:center;
margin-bottom:30px;

box-shadow:0px 0px 40px rgba(255,0,150,0.4);
}

.hero h1{
font-size:58px;
margin-bottom:20px;
color:white !important;
}

.hero h3{
font-size:28px;
color:white !important;
}

.hero p{
font-size:22px;
color:white !important;
}

.card{
background:rgba(255,255,255,0.08);
padding:30px;
border-radius:20px;
text-align:center;
border:1px solid rgba(255,255,255,0.15);
}

.detect-box{
background:rgba(255,255,255,0.08);
padding:25px;
border-radius:20px;
margin-bottom:20px;
}

.result-box{
background:linear-gradient(
135deg,
#00c853,
#64dd17
);

padding:20px;
border-radius:20px;
text-align:center;
font-size:28px;
font-weight:bold;
color:white;
}

.history-box{
background:rgba(255,255,255,0.08);
padding:15px;
border-radius:15px;
margin-bottom:10px;
color:white;
}

</style>
""", unsafe_allow_html=True)

# ==========================
# SIDEBAR
# ==========================

st.sidebar.title("✋ Navigation")

page = st.sidebar.radio(
    "Choose Page",
    [
        "🏠 Home",
        "🔍 Detect Gesture",
        "ℹ About"
    ]
)

# ==========================
# HOME PAGE
# ==========================

if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>✋ Smart Gesture Detection System</h1>
        <h3>AI Powered Hand Gesture Recognition</h3>
        <p>
        Upload a hand image and instantly detect gestures
        using Machine Learning and Computer Vision.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="card">
        <h2>⚡ Fast</h2>
        <p>Instant Prediction</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="card">
        <h2>🤖 AI Powered</h2>
        <p>Machine Learning Based</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="card">
        <h2>🎯 Smart Detection</h2>
        <p>10 Gesture Classes</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.success("Open 'Detect Gesture' from the sidebar to start.")

# ==========================
# DETECT PAGE
# ==========================

elif page == "🔍 Detect Gesture":

    st.title("🔍 Hand Gesture Detection")

    st.markdown("""
    <div class="detect-box">
        <h3>Upload a Hand Gesture Image</h3>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file)

        col1, col2 = st.columns([2,1])

        with col1:
            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

        img = image.convert("L")
        img = img.resize((64,64))

        sample = np.array(img).flatten().reshape(1,-1)

        prediction = model.predict(sample)[0]

        result = gesture_names.get(
            prediction,
            prediction
        )

        confidence = np.max(
            model.predict_proba(sample)
        ) * 100

        st.session_state.history.append(result)

        with col2:

            st.markdown(
                f"""
                <div class="result-box">
                {result}
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            st.progress(
                int(confidence)
            )

            st.info(
                f"Confidence Score: {confidence:.2f}%"
            )

# ==========================
# HISTORY
# ==========================

    st.write("")
    st.write("")

    st.subheader("📜 Prediction History")

    if len(st.session_state.history) == 0:

        st.warning("No predictions yet.")

    else:

        for item in st.session_state.history[::-1]:

            st.markdown(
                f"""
                <div class="history-box">
                ✅ {item}
                </div>
                """,
                unsafe_allow_html=True
            )

# ==========================
# ABOUT PAGE
# ==========================

elif page == "ℹ About":

    st.markdown("""
    <div class="hero">
        <h1>ℹ About This Project</h1>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
### 🚀 Technologies Used

- Python
- Streamlit
- NumPy
- Pillow
- Scikit-Learn

### ✨ Features

- AI Gesture Recognition
- Upload Image Detection
- Confidence Score
- Prediction History
- Modern UI

### 🎯 Supported Gestures

🖐 Palm

✌ L

✊ Fist

👊 Fist Moved

👍 Thumb

☝ Index

👌 OK

🤚 Palm Moved

🤏 C

👇 Down
""")