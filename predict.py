import pickle

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

user_message = input("Enter your message: ")

message_vector = vectorizer.transform([user_message])

prediction = model.predict(message_vector)

probability = model.predict_proba(message_vector)

if prediction[0] == 1:
    print("\n🚫 This message is SPAM")
else:
    print("\n✅ This message is HAM")

print(f"Confidence : {max(probability[0]) * 100:.2f}%")