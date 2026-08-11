"""
demo.py
--------
Standalone command-line demo of the AI E-Commerce Recommendation System.
Run this to see all three recommendation strategies in action without
starting the Flask server.

Usage:
    python demo.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader import load_products, load_users, load_ratings
from content_based import ContentBasedRecommender
from collaborative_filtering import CollaborativeFilteringRecommender
from hybrid_recommender import HybridRecommender


def line(title=""):
    print("\n" + "=" * 70)
    if title:
        print(title)
        print("=" * 70)


def show(df):
    if df is None or len(df) == 0:
        print("  (no results)")
        return
    for _, row in df.iterrows():
        cols = [f"{k}={v}" for k, v in row.items() if k not in ("product_id",)]
        print(f"  #{row['product_id']:<3} " + " | ".join(str(c) for c in cols))


def main():
    products = load_products()
    users = load_users()
    ratings = load_ratings()

    line("AI E-COMMERCE RECOMMENDATION SYSTEM — DEMO")
    print(f"Catalog: {len(products)} products | Users: {len(users)} | Interactions: {len(ratings)}")

    content_engine = ContentBasedRecommender(products)
    collab_engine = CollaborativeFilteringRecommender(ratings, products)
    hybrid_engine = HybridRecommender(products, ratings)

    demo_user = 101
    demo_product = 1

    line(f"1) CONTENT-BASED — products similar to product #{demo_product}")
    show(content_engine.similar_products(demo_product, top_n=5))

    line(f"2) COLLABORATIVE FILTERING (user-based) — recommendations for user #{demo_user}")
    show(collab_engine.recommend_user_based(demo_user, top_n=5))

    line(f"3) COLLABORATIVE FILTERING (item-based) — recommendations for user #{demo_user}")
    show(collab_engine.recommend_item_based(demo_user, top_n=5))

    line(f"4) HYBRID — blended recommendations for user #{demo_user}")
    show(hybrid_engine.recommend(demo_user, top_n=5))

    line("5) COLD START — trending fallback for a brand-new user (#999, no history)")
    show(hybrid_engine.recommend(999, top_n=5))

    line("Done. Start the web dashboard with: python app.py")


if __name__ == "__main__":
    main()
