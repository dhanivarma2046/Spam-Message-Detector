import pandas as pd
import tkinter as tk
from tkinter import messagebox
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ---------- DATASET ----------
data = {
    "message": [
        "Congratulations! You won a free lottery",
        "Click here to claim your prize",
        "You have won cash reward",
        "Win money now",
        "Limited offer buy now",
        "Free entry in a weekly competition",
        "Congratulations you won ₹50000",
        "Urgent! Claim your reward",
        "Get rich fast",
        "Click here for free gifts",

        "Hello, how are you?",
        "Are we meeting tomorrow?",
        "Please send me the notes",
        "Your assignment is due today",
        "Let's go for lunch",
        "Call me when you reach home",
        "Good morning",
        "See you tomorrow",
        "Happy birthday",
        "Please check your email"
    ],
    "label": [
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",

        "ham", "ham", "ham", "ham", "ham",
        "ham", "ham", "ham", "ham", "ham"
    ]
}

df = pd.DataFrame(data)

# ---------- ML MODEL ----------
cv = CountVectorizer()
X = cv.fit_transform(df["message"])
Y = df["label"]

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression()
model.fit(X_train, Y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(Y_test, predictions)

# ---------- FUNCTION ----------
def detect_spam():
    email = email_text.get("1.0", tk.END).strip()

    if email == "":
        messagebox.showwarning("Input Error", "Please enter an email/message")
        return

    email_vector = cv.transform([email])
    result = model.predict(email_vector)

    if result[0] == "spam":
        result_label.config(
            text="⚠️ SPAM EMAIL DETECTED",
            fg="red"
        )
    else:
        result_label.config(
            text="✅ NOT SPAM (HAM)",
            fg="green"
        )

def clear_text():
    email_text.delete("1.0", tk.END)
    result_label.config(text="")

# ---------- GUI ----------
root = tk.Tk()
root.title("Spam Email Detector")
root.geometry("700x500")
root.configure(bg="#F5F5F5")

title = tk.Label(
    root,
    text="Spam Email Detector",
    font=("Arial", 24, "bold"),
    bg="#F5F5F5",
    fg="#222831"
)
title.pack(pady=20)

accuracy_label = tk.Label(
    root,
    text=f"Model Accuracy: {accuracy*100:.2f}%",
    font=("Arial", 12, "bold"),
    bg="#F5F5F5",
    fg="#0F4C75"
)
accuracy_label.pack(pady=5)

email_label = tk.Label(
    root,
    text="Enter Email / Message:",
    font=("Arial", 14),
    bg="#F5F5F5"
)
email_label.pack(pady=10)

email_text = tk.Text(
    root,
    height=8,
    width=60,
    font=("Arial", 12)
)
email_text.pack(pady=10)

button_frame = tk.Frame(root, bg="#F5F5F5")
button_frame.pack(pady=10)

detect_button = tk.Button(
    button_frame,
    text="Detect",
    width=15,
    bg="#4CAF50",
    fg="white",
    font=("Arial", 12, "bold"),
    command=detect_spam
)
detect_button.grid(row=0, column=0, padx=10)

clear_button = tk.Button(
    button_frame,
    text="Clear",
    width=15,
    bg="#F44336",
    fg="white",
    font=("Arial", 12, "bold"),
    command=clear_text
)
clear_button.grid(row=0, column=1, padx=10)

result_label = tk.Label(
    root,
    text="",
    font=("Arial", 18, "bold"),
    bg="#F5F5F5"
)
result_label.pack(pady=20)

root.mainloop()