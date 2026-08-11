"""
content_based.py
------------------
Content-based recommender: recommends products similar to ones a user
has already liked, based on TF-IDF similarity over product text
(category, brand, description, tags).
"""

from typing import List
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    def __init__(self, products: pd.DataFrame):
        self.products = products.reset_index(drop=True)
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._tfidf_matrix = self._vectorizer.fit_transform(self.products["content"])
        self._similarity = cosine_similarity(self._tfidf_matrix)
        self._id_to_idx = {
            pid: idx for idx, pid in enumerate(self.products["product_id"])
        }

    def similar_products(self, product_id: int, top_n: int = 5) -> pd.DataFrame:
        """Return the top_n products most similar to the given product."""
        if product_id not in self._id_to_idx:
            raise ValueError(f"Unknown product_id: {product_id}")

        idx = self._id_to_idx[product_id]
        scores = list(enumerate(self._similarity[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        # skip itself (first result)
        scores = [s for s in scores if s[0] != idx][:top_n]

        result_idx = [i for i, _ in scores]
        result = self.products.iloc[result_idx].copy()
        result["similarity_score"] = [round(s, 4) for _, s in scores]
        return result[["product_id", "name", "category", "brand", "price", "similarity_score"]]

    def recommend_for_liked_products(self, liked_product_ids: List[int], top_n: int = 5) -> pd.DataFrame:
        """
        Recommend products based on a set of products the user has liked/purchased.
        Aggregates similarity scores across all liked products.
        """
        liked_idxs = [self._id_to_idx[pid] for pid in liked_product_ids if pid in self._id_to_idx]
        if not liked_idxs:
            return pd.DataFrame()

        agg_scores = self._similarity[liked_idxs].mean(axis=0)
        scored = list(enumerate(agg_scores))
        # exclude already-liked products
        scored = [s for s in scored if s[0] not in liked_idxs]
        scored = sorted(scored, key=lambda x: x[1], reverse=True)[:top_n]

        result_idx = [i for i, _ in scored]
        result = self.products.iloc[result_idx].copy()
        result["relevance_score"] = [round(s, 4) for _, s in scored]
        return result[["product_id", "name", "category", "brand", "price", "relevance_score"]]


if __name__ == "__main__":
    from data_loader import load_products

    products = load_products()
    engine = ContentBasedRecommender(products)
    print("Similar to product 1 (Wireless Bluetooth Headphones):")
    print(engine.similar_products(1, top_n=5))
