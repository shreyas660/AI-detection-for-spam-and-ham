import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# Page Configuration
st.set_page_config(page_title="AI Phishing Detector", page_icon="🛡️", layout="wide")

# Custom CSS for a better look
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stTextArea textarea { font-size: 1.1rem !important; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #007bff; color: white; }
    </style>
    """, unsafe_allow_html=True)

# 1. Load data
@st.cache_data
def load_data():
    df = pd.read_csv("spam.csv", sep='\t', names=['label', 'message'])
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

df = load_data()

# 2. Train Model
cv = CountVectorizer()
X = cv.fit_transform(df['message'])
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = MultinomialNB()
model.fit(X_train, y_train)

# --- SIDEBAR (Analytics & Reports) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2091/2091665.png", width=100)
    st.title("Project Dashboard")
    st.info("System: AI-Based Email Spam & Phishing Detection [cite: 103]")
    st.subheader("Model Accuracy ")
    acc = model.score(X_test, y_test)
    st.metric(label="Accuracy Score", value=f"{acc*100:.2f}%")
    st.write("Dataset Size: 5,572 messages")

# --- MAIN UI ---
st.title("🛡️ Cyber Security: Phishing Detection")
st.write("Analyze email headers and content to detect malicious intent[cite: 107, 110].")

col1, col2 = st.columns([2, 1])

with col1:
    user_input = st.text_area("📧 Enter Email/Message Content:", placeholder="Paste text here...", height=250)
    
    if st.button("🚀 Analyze for Threats"):
        if user_input:
            data = cv.transform([user_input]).toarray()
            prediction = model.predict(data)
            
            st.divider()
            if prediction[0] == 1:
                st.error("### 🚨 High Risk Detected: SPAM / PHISHING")
                st.warning("This message shows patterns common in cyber fraud.")
            else:
                st.success("### ✅ Safe: LEGITIMATE")
                st.balloons()
        else:
            st.info("Please enter some text to analyze.")

with col2:
    st.subheader("Helpful Tips")
    st.write("- **Check for urgency:** 'Act now!'")
    st.write("- **Suspicious links:** Fake bank URLs.")
    st.write("- **Poor Grammar:** Common in phishing.")