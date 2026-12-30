from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
from scipy.sparse import hstack
import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Init
app = Flask(__name__)
CORS(app)

# Load model
model = joblib.load("fake_job_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Setup NLP tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# SAME cleaning function (VERY IMPORTANT)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))

    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return " ".join(words)

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    text = data.get("text", "")

    # Preprocess
    clean = clean_text(text)
    text_vec = tfidf.transform([clean])

    # Default structured features (since UI doesn’t send them)
    struct = np.array([[0, 0, 0]])

    final_input = hstack([text_vec, struct])

    # Prediction
    prob = model.predict_proba(final_input)[0][1]
    pred = model.predict(final_input)[0]

    verdict = "Scam" if pred == 1 else "Safe"
    score = round(prob * 100, 2)

    # Simple explanation
    keywords = ["fee", "pay", "whatsapp", "urgent", "no interview"]
    flags = [k for k in keywords if k in text.lower()]

    reason = (
        f"Suspicious indicators found: {', '.join(flags)}"
        if flags else
        "No major scam indicators detected."
    )

    return jsonify({
        "verdict": verdict,
        "score": score,
        "reason": reason,
        "flags": flags
    })

if __name__ == '__main__':
    app.run(debug=True)