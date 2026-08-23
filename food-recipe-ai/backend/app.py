from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)  # allow frontend (different port) to call this backend

# ---- Load and prepare the data once, when the server starts ----
df = pd.read_csv("recipes.csv")
df["ingredients_text"] = df["ingredients"].apply(lambda x: str(x).lower())

vectorizer = TfidfVectorizer(stop_words="english")
recipe_vectors = vectorizer.fit_transform(df["ingredients_text"])


def suggest_recipes(user_ingredients, top_n=5):
    user_text = " ".join(user_ingredients).lower()
    user_vector = vectorizer.transform([user_text])
    scores = cosine_similarity(user_vector, recipe_vectors).flatten()

    top_indices = scores.argsort()[-top_n:][::-1]
    results = []
    for i in top_indices:
        if scores[i] <= 0:
            continue  # skip recipes with zero overlap
        results.append({
            "title": df.iloc[i]["title"],
            "ingredients": df.iloc[i]["ingredients"],
            "instructions": df.iloc[i]["instructions"],
            "match_score": round(float(scores[i]) * 100, 1)
        })
    return results


@app.route("/")
def home():
    return "Food Recipe AI Backend is running!"


@app.route("/api/suggest", methods=["POST"])
def suggest():
    # Ensure JSON parsing only if Content-Type is correct
    if not request.is_json:
        return jsonify({"error": "Request must be JSON with Content-Type: application/json"}), 415

    data = request.get_json()
    ingredients = data.get("ingredients", [])

    if not ingredients:
        return jsonify({"error": "Please provide at least one ingredient."}), 400

    results = suggest_recipes(ingredients)
    return jsonify({"results": results})


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "recipes_loaded": len(df)})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
