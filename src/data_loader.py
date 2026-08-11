"""
data_loader.py
----------------
Loads and prepares the product catalog, user profiles, and interaction
(ratings) data used by the recommendation engines.
"""

import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def load_products(path: str = None) -> pd.DataFrame:
    """Load the product catalog."""
    path = path or os.path.join(DATA_DIR, "products.csv")
    df = pd.read_csv(path)
    # Combine text fields into a single "content" field used for
    # content-based similarity (TF-IDF).
    df["content"] = (
        df["category"].fillna("") + " " +
        df["brand"].fillna("") + " " +
        df["description"].fillna("") + " " +
        df["tags"].fillna("")
    ).str.lower()
    return df


def load_users(path: str = None) -> pd.DataFrame:
    """Load user profile data."""
    path = path or os.path.join(DATA_DIR, "users.csv")
    return pd.read_csv(path)


def load_ratings(path: str = None) -> pd.DataFrame:
    """Load user-product interaction/ratings data."""
    path = path or os.path.join(DATA_DIR, "ratings.csv")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


def build_user_item_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """Pivot interactions into a user x product ratings matrix (0 = no interaction)."""
    matrix = ratings.pivot_table(
        index="user_id", columns="product_id", values="rating", fill_value=0
    )
    return matrix


if __name__ == "__main__":
    products = load_products()
    users = load_users()
    ratings = load_ratings()
    print(f"Loaded {len(products)} products, {len(users)} users, {len(ratings)} interactions")
    print(build_user_item_matrix(ratings).shape)
