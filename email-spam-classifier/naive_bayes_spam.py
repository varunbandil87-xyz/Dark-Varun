# ============================================================
# NAIVE BAYES - SPAM EMAIL DETECTION
# VS CODE + CSV VERSION
# ============================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# STEP 1: LOAD DATASET
df = pd.read_csv("spam_dataset.csv")

print("\n========== DATASET ==========")
print(df)
print("\nTotal messages:", len(df))


# STEP 2: INPUT AND OUTPUT
X = df["message"]
y = df["label"]


# STEP 3: TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT ==========")
print("Training messages:", len(X_train))
print("Testing messages :", len(X_test))


# STEP 4: TEXT -> NUMBERS
vectorizer = CountVectorizer()

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print("\n========== FEATURES ==========")
print(vectorizer.get_feature_names_out())


# STEP 5: CREATE NAIVE BAYES MODEL
model = MultinomialNB()


# STEP 6: TRAIN MODEL
model.fit(X_train_vectorized, y_train)

print("\nNaive Bayes model trained successfully!")


# STEP 7: PREDICTIONS
y_pred = model.predict(X_test_vectorized)

print("\n========== ACTUAL VALUES ==========")
print(y_test.values)

print("\n========== PREDICTED VALUES ==========")
print(y_pred)


# STEP 8: ACCURACY
accuracy = accuracy_score(y_test, y_pred)

print("\n========== ACCURACY ==========")
print("Accuracy:", accuracy)
print("Accuracy percentage:", round(accuracy * 100, 2), "%")


# STEP 9: CONFUSION MATRIX
labels = ["not_spam", "spam"]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

print("\nMatrix format:")
print("[[TN  FP]")
print(" [FN  TP]]")


# STEP 10: CLASSIFICATION REPORT
print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(y_test, y_pred))


# STEP 11: GRAPH OF CONFUSION MATRIX
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot()

plt.title("Naive Bayes - Spam Email Confusion Matrix")
plt.tight_layout()
plt.show()


# STEP 12: TEST A NEW EMAIL
new_email = [
    "Congratulations you won a free money prize"
]

new_email_vectorized = vectorizer.transform(new_email)

prediction = model.predict(new_email_vectorized)

print("\n========== NEW EMAIL ==========")
print("Email:", new_email[0])
print("Prediction:", prediction[0])


# STEP 13: PROBABILITY
probability = model.predict_proba(new_email_vectorized)

print("\n========== PROBABILITY ==========")
print("Classes:", model.classes_)

for class_name, prob in zip(model.classes_, probability[0]):
    print(class_name, "=", round(prob * 100, 2), "%")


print("\n======================================")
print("Naive Bayes program completed!")
print("======================================")
