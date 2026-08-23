# Ingredient → Recipe Finder (AI Model)

A simple full-stack app: type the ingredients you have, and it suggests matching
recipes using a TF-IDF + cosine similarity model (no training needed).

```
food-recipe-ai/
├── backend/
│   ├── app.py            # Flask API + matching model
│   ├── requirements.txt
│   └── recipes.csv       # sample recipe dataset (12 recipes — swap for a bigger one anytime)
└── frontend/
    └── index.html         # plain HTML/CSS/JS UI
```

## Step 1 — Install Python (if you don't have it)
Check with:
```bash
python3 --version
```
If missing, install Python 3.9+ from python.org.

## Step 2 — Set up the backend
```bash
cd food-recipe-ai/backend
pip install -r requirements.txt
```

## Step 3 — Run the backend
```bash
python3 app.py
```
You should see something like:
```
Running on http://127.0.0.1:5000
```
Leave this terminal window open — it's your live API server.

Test it works by opening this in a browser: http://127.0.0.1:5000/api/health
You should see `{"status": "ok", "recipes_loaded": 12}`.

## Step 4 — Run the frontend
No install needed — it's a plain HTML file. Just open it:
- **Easiest:** double-click `frontend/index.html` to open it in your browser
- **Better (avoids some browser quirks):** in a new terminal:
  ```bash
  cd food-recipe-ai/frontend
  python3 -m http.server 8000
  ```
  Then open http://localhost:8000 in your browser.

## Step 5 — Use it
1. Type an ingredient (e.g. `chicken`) → click **Add**
2. Add a few more (e.g. `garlic`, `rice`, `onion`)
3. Click **Find Recipes**
4. See ranked recipe matches with a match score

## How the "AI model" works
1. Each recipe's ingredient list is converted into a **TF-IDF vector**
   (a numeric representation of which words matter most).
2. Your typed ingredients are converted into the same kind of vector.
3. **Cosine similarity** compares your vector against every recipe vector,
   producing a 0–100% match score.
4. The top-scoring recipes are returned to the frontend.

This is a form of AI (machine learning based information retrieval) — it's not
a neural network, but it's exactly this kind of technique that powers real
search/recommendation systems, and it runs instantly with no GPU needed.

## Next steps to level it up
- **Bigger dataset:** replace `recipes.csv` with a real one, e.g. search Kaggle
  for "Food.com Recipes" (~230k recipes). Keep the same column names
  (`title`, `ingredients`, `instructions`) or update `app.py` to match.
- **Smarter matching:** swap TF-IDF for sentence embeddings using the
  `sentence-transformers` Python library — this understands that "tomato" and
  "cherry tomatoes" are related, which TF-IDF alone can miss.
- **Filters:** add cuisine type, max cook time, or dietary restriction filters
  to the search.
- **Deploy it:** host the backend on Render/Railway (free tiers) and the
  frontend on Netlify/Vercel so it's live on the internet, not just localhost.
- **True generation:** fine-tune a small language model (e.g. T5) on recipe
  text to *write new* recipes from ingredients instead of matching existing
  ones — needs a GPU and more ML experience.

## Troubleshooting
- **"Could not reach the backend"** → make sure `python3 app.py` is still
  running in its terminal, and that it says port `5000`.
- **CORS errors in browser console** → confirm `flask-cors` installed
  correctly (`pip install flask-cors`) and that `CORS(app)` line is in `app.py`.
- **No matches found** → try more common ingredient words (e.g. `garlic`
  instead of `fresh minced garlic cloves`), since the sample dataset is small.
