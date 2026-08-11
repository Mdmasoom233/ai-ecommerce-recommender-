"""
hybrid_recommender.py
------------------------
Hybrid recommendation engine that blends content-based and
collaborative-filtering scores into a single ranked list. Also
handles the "cold start" case (new users with no history) by
falling back to trending/popular products.
"""

import pandas as pd

from content_based import ContentBasedRecommender
from collaborative_filtering import CollaborativeFilteringRecommender


class HybridRecommender:
    def __init__(self, products: pd.DataFrame, ratings: pd.DataFrame,
                 content_weight: float = 0.5, collab_weight: float = 0.5):
        self.products = products
        self.ratings = ratings
        self.content_weight = content_weight
        self.collab_weight = collab_weight

        self.content_engine = ContentBasedRecommender(products)
        self.collab_engine = CollaborativeFilteringRecommender(ratings, products)

        self._popular_products = self._compute_popularity()

    def _compute_popularity(self) -> pd.DataFrame:
        """Fallback ranking by number of purchases + average rating (for cold start)."""
        stats = self.ratings.groupby("product_id").agg(
            interactions=("rating", "count"),
            avg_rating=("rating", "mean"),
        )
        stats["popularity_score"] = stats["interactions"] * stats["avg_rating"]
        merged = self.products.set_index("product_id").join(stats)
        merged = merged.sort_values("popularity_score", ascending=False)
        return merged.reset_index()

    def recommend(self, user_id: int, top_n: int = 5) -> pd.DataFrame:
        """
        Produce a blended recommendation list for a user.
        Falls back to trending products if the user has no history.
        """
        has_history = user_id in self.collab_engine.user_item_matrix.index and \
            self.collab_engine.user_item_matrix.loc[user_id].sum() > 0

        if not has_history:
            return self.trending(top_n=top_n)

        user_ratings = self.collab_engine.user_item_matrix.loc[user_id]
        liked_products = user_ratings[user_ratings >= 4].index.tolist()

        content_scores = self.content_engine.recommend_for_liked_products(
            liked_products, top_n=len(self.products)
        )
        collab_scores = self.collab_engine.recommend_item_based(
            user_id, top_n=len(self.products)
        )

        # Normalize scores to [0, 1] before blending
        content_scores = content_scores.rename(columns={"relevance_score": "score"})
        collab_scores = collab_scores.rename(columns={"predicted_score": "score"})

        def normalize(df):
            if df.empty or df["score"].max() == df["score"].min():
                df["score_norm"] = 0.0
            else:
                df["score_norm"] = (df["score"] - df["score"].min()) / (
                    df["score"].max() - df["score"].min()
                )
            return df

        content_scores = normalize(content_scores)
        collab_scores = normalize(collab_scores)

        merged = pd.merge(
            content_scores[["product_id", "score_norm"]],
            collab_scores[["product_id", "score_norm"]],
            on="product_id", how="outer", suffixes=("_content", "_collab")
        ).fillna(0)

        merged["final_score"] = (
            self.content_weight * merged["score_norm_content"] +
            self.collab_weight * merged["score_norm_collab"]
        )

        already_seen = set(user_ratings[user_ratings > 0].index)
        merged = merged[~merged["product_id"].isin(already_seen)]
        merged = merged.sort_values("final_score", ascending=False).head(top_n)

        result = self.products.set_index("product_id").loc[merged["product_id"]].copy()
        result["final_score"] = merged["final_score"].round(4).values
        return result.reset_index()[["product_id", "name", "category", "brand", "price", "final_score"]]

    def trending(self, top_n: int = 5) -> pd.DataFrame:
        """Popularity-based fallback recommendations (cold start)."""
        cols = ["product_id", "name", "category", "brand", "price", "popularity_score"]
        return self._popular_products[cols].head(top_n)


if __name__ == "__main__":
    from data_loader import load_products, load_ratings

    products = load_products()
    ratings = load_ratings()
    hybrid = HybridRecommender(products, ratings)

    print("Hybrid recommendations for user 101:")
    print(hybrid.recommend(101, top_n=5))

    print("\nTrending / cold-start recommendations (new user 999):")
    print(hybrid.recommend(999, top_n=5))
