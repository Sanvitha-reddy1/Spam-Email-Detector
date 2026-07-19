import streamlit as st
import pickle

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file) 

st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧",
    layout="centered"
)

# Main Heading
st.title("📧 Spam Email Detector")

# Small description
st.write("Detect whether a message is **Spam** or **Ham** using Machine Learning.")

user_message = st.text_area(
    "Enter your message",
    placeholder="Type or paste your message here..."
)
# st.write("You typed:")
# st.write(user_message)

predict = st.button("🔍 Predict")

if predict:
    if(user_message.strip() ==''):
        st.warning("Type or paste the message to predict")
    else:
        with st.spinner("Analyzing your message..."):
            message_vector = vectorizer.transform([user_message])
            prediction = model.predict(message_vector)
            probability = model.predict_proba(message_vector)
            confidence = max(probability[0]) * 100
            
        if prediction[0] == 1:
            st.error("🚫 Spam Detected")
            st.write("This message appears to be spam. Avoid clicking links or sharing personal information.")
        else:
            st.success("✅ Legitimate Message")
            st.write("This message appears to be safe and not classified as spam.")

        st.write(f"Prediction Confidence : {confidence:.2f}")