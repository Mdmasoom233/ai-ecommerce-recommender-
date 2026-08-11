"""
app.py
-------
Flask REST API + simple web dashboard for the AI E-Commerce
Recommendation System.

Run with:
    python app.py
Then open http://localhost:5000 in your browser.

Endpoints:
    GET /                                -> HTML dashboard
    GET /api/products                    -> list all products
    GET /api/users                       -> list all users
    GET /api/recommend/<user_id>         -> hybrid recommendations
    GET /api/recommend/<user_id>?method=content|collaborative|hybrid
    GET /api/similar/<product_id>        -> content-based "similar products"
    GET /api/trending                    -> popularity-based fallback list
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from flask import Flask, jsonify, render_template, request

from data_loader import load_products, load_users, load_ratings
from content_based import ContentBasedRecommender
from collaborative_filtering import CollaborativeFilteringRecommender
from hybrid_recommender import HybridRecommender

app = Flask(__name__)

# Load data & initialize engines once at startup
products_df = load_products()
users_df = load_users()
ratings_df = load_ratings()

content_engine = ContentBasedRecommender(products_df)
collab_engine = CollaborativeFilteringRecommender(ratings_df, products_df)
hybrid_engine = HybridRecommender(products_df, ratings_df)


@app.route("/")
def dashboard():
    return render_template(
        "index.html",
        users=users_df.to_dict(orient="records"),
        products=products_df.to_dict(orient="records"),
    )


@app.route("/api/products")
def api_products():
    cols = ["product_id", "name", "category", "brand", "price", "description"]
    return jsonify(products_df[cols].to_dict(orient="records"))


@app.route("/api/users")
def api_users():
    return jsonify(users_df.to_dict(orient="records"))


@app.route("/api/recommend/<int:user_id>")
def api_recommend(user_id):
    method = request.args.get("method", "hybrid")
    top_n = int(request.args.get("top_n", 5))

    try:
        if method == "content":
            user_ratings = collab_engine.user_item_matrix.loc[user_id]
            liked = user_ratings[user_ratings >= 4].index.tolist()
            result = content_engine.recommend_for_liked_products(liked, top_n=top_n)
        elif method == "collaborative":
            result = collab_engine.recommend_item_based(user_id, top_n=top_n)
        else:
            result = hybrid_engine.recommend(user_id, top_n=top_n)
    except (KeyError, ValueError):
        result = hybrid_engine.trending(top_n=top_n)

    return jsonify({
        "user_id": user_id,
        "method": method,
        "recommendations": result.to_dict(orient="records"),
    })


@app.route("/api/similar/<int:product_id>")
def api_similar(product_id):
    top_n = int(request.args.get("top_n", 5))
    try:
        result = content_engine.similar_products(product_id, top_n=top_n)
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    return jsonify({
        "product_id": product_id,
        "similar_products": result.to_dict(orient="records"),
    })


@app.route("/api/trending")
def api_trending():
    top_n = int(request.args.get("top_n", 5))
    result = hybrid_engine.trending(top_n=top_n)
    return jsonify(result.to_dict(orient="records"))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
