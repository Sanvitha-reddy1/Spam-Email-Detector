# 📧 Spam Email Detection using Machine Learning

A Machine Learning-based web application that classifies messages as **Spam** or **Legitimate** using the **Multinomial Naive Bayes** algorithm. The application is built with **Python**, **Scikit-learn**, and **Streamlit**, allowing users to enter a message and instantly receive a prediction along with the model's confidence score.

---

## 🚀 Features

- 📩 Detects whether a message is Spam or Legitimate
- 🧹 Data preprocessing and cleaning
- 🔤 Text vectorization using CountVectorizer
- 🤖 Machine Learning model using Multinomial Naive Bayes
- 📊 Displays prediction confidence
- 🌐 Interactive web application built with Streamlit
- 💾 Model saved using Pickle for quick predictions

---

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Pickle

---

## 📂 Project Structure

```
Spam-email-detection/
│── spam.csv
│── main.py
│── app.py
│── model.pkl
│── vectorizer.pkl
│── requirements.txt
│── README.md
```

---

## 📖 Project Workflow

1. Load the SMS Spam Collection dataset.
2. Clean the dataset by removing unnecessary columns and duplicates.
3. Encode labels:
   - Spam → 1
   - Legitimate → 0
4. Convert text messages into numerical features using **CountVectorizer**.
5. Split the dataset into training and testing sets.
6. Train the **Multinomial Naive Bayes** classifier.
7. Evaluate the model using:
   - Accuracy
   - Confusion Matrix
   - Classification Report
8. Save the trained model and vectorizer using Pickle.
9. Build an interactive web application using Streamlit.

---

## 📊 Model Performance

- **Algorithm:** Multinomial Naive Bayes
- **Vectorizer:** CountVectorizer
- **Dataset:** SMS Spam Collection Dataset
- **Accuracy:** **98.26%**

---

## ▶️ How to Run

### 1. Clone the repository

```bash
git clone https://github.com/your-username/Spam-email-detection.git
```

### 2. Navigate to the project folder

```bash
cd Spam-email-detection
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your default browser.

---

## 📸 Screenshots

<img width="1681" height="815" alt="Screenshot 2026-07-19 235520" src="https://github.com/user-attachments/assets/0bafa293-c4ad-4d72-94b7-62d69b72f04b" />

## 📚 Libraries Used

- pandas
- numpy
- scikit-learn
- streamlit
- pickle

---

## 🎯 Learning Outcomes

Through this project, I learned:

- Data preprocessing
- Text classification
- Feature extraction using CountVectorizer
- Supervised Machine Learning
- Model evaluation
- Model serialization using Pickle
- Building interactive ML applications with Streamlit

---

## 🔮 Future Improvements

- TF-IDF Vectorizer
- Compare multiple Machine Learning algorithms
- Deep Learning (LSTM/BERT)
- Email attachment analysis
- URL detection
- Deploy the application online

---

## 👩‍💻 Author

**Sanvitha Reddy**

GitHub: https://github.com/Sanvitha-reddy1

---

⭐ If you found this project useful, consider giving it a star!
