"""
collaborative_filtering.py
----------------------------
User-based and item-based collaborative filtering using cosine
similarity over the user-item ratings matrix.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class CollaborativeFilteringRecommender:
    def __init__(self, ratings: pd.DataFrame, products: pd.DataFrame):
        self.ratings = ratings
        self.products = products.set_index("product_id")
        self.user_item_matrix = ratings.pivot_table(
            index="user_id", columns="product_id", values="rating", fill_value=0
        )
        self.user_similarity = pd.DataFrame(
            cosine_similarity(self.user_item_matrix),
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index,
        )
        self.item_similarity = pd.DataFrame(
            cosine_similarity(self.user_item_matrix.T),
            index=self.user_item_matrix.columns,
            columns=self.user_item_matrix.columns,
        )

    def recommend_user_based(self, user_id: int, top_n: int = 5, k_neighbors: int = 3) -> pd.DataFrame:
        """Recommend products based on similar users' preferences."""
        if user_id not in self.user_item_matrix.index:
            raise ValueError(f"Unknown user_id: {user_id}")

        sims = self.user_similarity.loc[user_id].drop(user_id).sort_values(ascending=False)
        neighbors = sims.head(k_neighbors)

        already_rated = self.user_item_matrix.loc[user_id]
        already_rated_ids = set(already_rated[already_rated > 0].index)

        weighted_scores = pd.Series(0.0, index=self.user_item_matrix.columns)
        sim_sum = pd.Series(0.0, index=self.user_item_matrix.columns)

        for neighbor_id, sim_score in neighbors.items():
            if sim_score <= 0:
                continue
            neighbor_ratings = self.user_item_matrix.loc[neighbor_id]
            weighted_scores += sim_score * neighbor_ratings
            sim_sum += sim_score * (neighbor_ratings > 0)

        with np.errstate(divide="ignore", invalid="ignore"):
            predicted = (weighted_scores / sim_sum.replace(0, np.nan)).fillna(0)

        predicted = predicted.drop(labels=already_rated_ids, errors="ignore")
        top_ids = predicted.sort_values(ascending=False).head(top_n)

        result = self.products.loc[top_ids.index].copy()
        result["predicted_score"] = [round(s, 3) for s in top_ids.values]
        result = result.reset_index()
        return result[["product_id", "name", "category", "brand", "price", "predicted_score"]]

    def recommend_item_based(self, user_id: int, top_n: int = 5) -> pd.DataFrame:
        """Recommend products similar to ones the user has already rated highly."""
        if user_id not in self.user_item_matrix.index:
            raise ValueError(f"Unknown user_id: {user_id}")

        user_ratings = self.user_item_matrix.loc[user_id]
        rated_items = user_ratings[user_ratings > 0]

        scores = pd.Series(0.0, index=self.user_item_matrix.columns)
        sim_totals = pd.Series(0.0, index=self.user_item_matrix.columns)

        for item_id, rating in rated_items.items():
            sims = self.item_similarity[item_id]
            scores += sims * rating
            sim_totals += sims.abs()

        with np.errstate(divide="ignore", invalid="ignore"):
            predicted = (scores / sim_totals.replace(0, np.nan)).fillna(0)

        predicted = predicted.drop(labels=rated_items.index, errors="ignore")
        top_ids = predicted.sort_values(ascending=False).head(top_n)

        result = self.products.loc[top_ids.index].copy()
        result["predicted_score"] = [round(s, 3) for s in top_ids.values]
        result = result.reset_index()
        return result[["product_id", "name", "category", "brand", "price", "predicted_score"]]


if __name__ == "__main__":
    from data_loader import load_products, load_ratings

    products = load_products()
    ratings = load_ratings()
    engine = CollaborativeFilteringRecommender(ratings, products)

    print("User-based recommendations for user 101:")
    print(engine.recommend_user_based(101, top_n=5))

    print("\nItem-based recommendations for user 101:")
    print(engine.recommend_item_based(101, top_n=5))
