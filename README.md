# 🛒 AI E-Commerce Recommendation System

A complete, runnable product recommendation engine for e-commerce, combining
**content-based filtering**, **collaborative filtering**, and a **hybrid
blended model** — plus a popularity fallback for cold-start (new) users.
Includes a Flask REST API and a web dashboard.

## Features

- **Content-based filtering** — TF-IDF + cosine similarity over product
  category, brand, description, and tags. Recommends items similar to what
  a user has liked.
- **Collaborative filtering** — both user-based and item-based, using
  cosine similarity over a user × product ratings matrix.
- **Hybrid recommender** — blends normalized content and collaborative
  scores (configurable weights) into one ranked list.
- **Cold-start handling** — new users with no history automatically get a
  popularity/trending fallback instead of an empty result.
- **REST API** (Flask) for programmatic access.
- **Web dashboard** — pick a user, switch between algorithms, and see a
  visual "blend meter" of how each recommendation was derived; click any
  catalog product to see its nearest neighbors.
- **CLI demo** — see all algorithms run in your terminal with one command.

## Project Structure

```
ai_ecommerce_recommender/
├── app.py                        # Flask API + dashboard server
├── demo.py                       # Standalone CLI demo (no server needed)
├── requirements.txt
├── README.md
├── data/
│   ├── products.csv              # 20 sample products
│   ├── users.csv                 # 8 sample users
│   └── ratings.csv               # 40 sample user-product interactions
├── src/
│   ├── data_loader.py            # CSV loading + user-item matrix builder
│   ├── content_based.py          # ContentBasedRecommender (TF-IDF)
│   ├── collaborative_filtering.py# CollaborativeFilteringRecommender
│   └── hybrid_recommender.py     # HybridRecommender + trending fallback
└── templates/
    └── index.html                # Web dashboard UI
```

## Setup

```bash
cd ai_ecommerce_recommender
pip install -r requirements.txt
```

## Usage

### Option 1 — Command-line demo (fastest way to see it work)

```bash
python demo.py
```

This prints results from every recommendation strategy for sample users
directly in your terminal — no server required.

### Option 2 — Web dashboard + API

```bash
python app.py
```

Then open **http://localhost:5000** in your browser. You can:
- Select a shopper from the dropdown
- Switch between Hybrid / Content / Collaborative recommendation methods
- Click any product in the catalog to see similar items

### API Reference

| Endpoint | Description |
|---|---|
| `GET /api/products` | List all products |
| `GET /api/users` | List all users |
| `GET /api/recommend/<user_id>` | Hybrid recommendations for a user |
| `GET /api/recommend/<user_id>?method=content` | Content-based only |
| `GET /api/recommend/<user_id>?method=collaborative` | Collaborative filtering only |
| `GET /api/recommend/<user_id>?top_n=10` | Control result count |
| `GET /api/similar/<product_id>` | Products similar to a given product |
| `GET /api/trending` | Popularity-based fallback list |

Example:
```bash
curl "http://localhost:5000/api/recommend/101?method=hybrid&top_n=5"
```

## How It Works

**Content-based:** each product's category, brand, description, and tags
are combined into one text field, vectorized with TF-IDF, and compared
using cosine similarity. Given a user's liked products, we average
similarity scores across all of them to rank the rest of the catalog.

**Collaborative filtering:** interactions are pivoted into a user × product
matrix (ratings, 0 = no interaction).
- *User-based*: find the most similar users (by rating pattern), then
  recommend what they rated highly that the target user hasn't seen.
- *Item-based*: for each product the user already rated, find similar
  products (by co-rating pattern across all users) and score candidates
  by weighted similarity.

**Hybrid:** normalizes content-based and collaborative scores to [0, 1]
and combines them with configurable weights (default 50/50). Users with
zero interaction history automatically fall back to a popularity ranking
(interaction count × average rating), which solves the classic
"cold start" problem.

## Extending This System

- **Swap in real data**: replace the CSVs in `data/` with exports from your
  actual product catalog and order/event history (keep the same column
  names, or adjust `data_loader.py`).
- **Add implicit feedback**: weight `view` vs `purchase` events differently
  in `ratings.csv` / `data_loader.py`.
- **Matrix factorization**: swap `CollaborativeFilteringRecommender` for an
  SVD/ALS-based model (e.g., via `scikit-surprise` or `implicit`) for
  larger catalogs.
- **Persistence**: cache the TF-IDF matrix and similarity matrices to disk
  (e.g. with `joblib`) so they don't recompute on every server restart.
- **A/B testing**: log which method (`content` / `collaborative` /
  `hybrid`) drove each click-through to compare performance over time.

## Requirements

- Python 3.9+
- pandas, scikit-learn, flask, numpy (see `requirements.txt`)
