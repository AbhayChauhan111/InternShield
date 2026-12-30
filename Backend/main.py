# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier

from scipy.sparse import hstack
from imblearn.over_sampling import SMOTE

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

# ==============================
# 2. LOAD DATA
# ==============================
df = pd.read_csv("fake_job_postings.csv")

# ==============================
# 3. DATA PREPROCESSING
# ==============================

# Fill missing values
df.fillna(" ", inplace=True)

# Combine text columns
df["text"] = (
        df["title"] + " " +
        df["company_profile"] + " " +
        df["description"] + " " +
        df["requirements"] + " " +
        df["benefits"]
)

# Target
y = df["fraudulent"]

# ==============================
# 4. TEXT CLEANING FUNCTION
# ==============================
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))

    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return " ".join(words)


df["clean_text"] = df["text"].apply(clean_text)

# ==============================
# 5. FEATURE ENGINEERING
# ==============================

# Text Features (TF-IDF)
tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2))

X_text = tfidf.fit_transform(df["clean_text"])

# Structured Features
structured_cols = ["telecommuting", "has_company_logo", "has_questions"]

X_struct = df[structured_cols].astype(float)

# Combine features
X = hstack([X_text, X_struct])

# ==============================
# 6. TRAIN TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==============================
# 7. HANDLE IMBALANCE (SMOTE)
# ==============================
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

# ==============================
# 8. MODEL (HIGH ACCURACY)
# ==============================
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ==============================
# 9. EVALUATION
# ==============================
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))

# ==============================
# 10. CONFUSION MATRIX
# ==============================
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==============================
# 11. ROC CURVE
# ==============================
fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], linestyle='--')
plt.title("ROC Curve")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.show()

# ==============================
# 12. SAVE MODEL (VERY IMPORTANT)
# ==============================

joblib.dump(model, "fake_job_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved!")


# ==============================
# 13. PREDICTION FUNCTION (FOR UI)
# ==============================
def predict_job(text, telecommuting=0, logo=0, questions=0):
    text = clean_text(text)
    text_vec = tfidf.transform([text])

    struct = np.array([[telecommuting, logo, questions]])

    final_input = hstack([text_vec, struct])

    prob = model.predict_proba(final_input)[0][1]
    pred = model.predict(final_input)[0]

    return {
        "prediction": "Fake Job" if pred == 1 else "Real Job",
        "fraud_probability": float(prob)
    }


# ==============================
# 14. TEST SAMPLE
# ==============================
sample = """
Job Title: Remote Data Entry Specialist (Immediate Start)

Company: Brightline Solutions Ltd.

Location: Remote (Work from Home)

Job Type: Full-Time / Part-Time

Salary: ₹45,000 – ₹85,000 per month + Performance बोनस

Job Description:
Brightline Solutions Ltd. is urgently hiring motivated individuals for simple data entry and form-filling tasks. No prior experience required. This is an excellent opportunity for students, freshers, and anyone looking to earn from home.

Responsibilities:
- Enter data into company systems accurately
- Review and verify information for errors
- Complete assigned tasks within deadlines
- Maintain confidentiality of sensitive information

Requirements:
- Basic computer knowledge
- Access to a laptop or smartphone
- Reliable internet connection
- Ability to work independently

Benefits:
- Flexible working hours
- Weekly payouts
- Easy workload
- Training provided after selection

How to Apply:
Interested candidates must register by paying a one-time refundable processing fee of ₹1,999 to activate their work account.

Contact HR on WhatsApp: +91 9XXXXXXXXX

Note:
Limited vacancies available. Selection on a first-come, first-served basis. Candidates who delay registration may lose this opportunity.

Disclaimer:
Processing fee will be refunded after successful completion of the first project.

Apply Now and start earning from home instantly!
"""

print(predict_job(sample))

# in backend
# model = joblib.load("fake_job_model.pkl")
# tfidf = joblib.load("tfidf_vectorizer.pkl")
# predict_job(user_input)
