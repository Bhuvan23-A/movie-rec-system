import pandas as pd
import numpy as np
from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity

class CollaborativeRecommender:
    """
    Collaborative Filtering Recommender using SVD Matrix Factorization (via SciPy).
    Predicts missing ratings and suggests top-N unseen movies.
    Includes latent-factor similarity calculations for math-based explanations.
    """
    def __init__(self, k: int = 20):
        self.k = k
        self.pivot = None
        self.user_means = None
        self.preds_df = None
        self.item_latent_similarity = None
        self.movie_id_to_idx = {}
        self.movie_idx_to_id = {}
        self.global_mean = 3.5

    def is_fitted(self) -> bool:
        """Checks if the model has been trained."""
        return self.preds_df is not None

    def fit(self, ratings_df: pd.DataFrame):
        """
        Fits SVD matrix factorization on the ratings matrix.
        Performs user-mean imputation and zero-centering for sparse SVD.
        """
        print(f"[Collaborative] Pivoting ratings and training SVD (k={self.k})...")
        if ratings_df.empty:
            print("[Collaborative] Error: Empty ratings dataframe.")
            return

        self.global_mean = float(ratings_df["rating"].mean())

        # 1. Pivot ratings to user-item matrix (userId x movieId)
        self.pivot = ratings_df.pivot(index="userId", columns="movieId", values="rating")
        
        # Keep track of column mappings for latent item similarities
        self.movie_id_to_idx = {m_id: idx for idx, m_id in enumerate(self.pivot.columns)}
        self.movie_idx_to_id = {idx: m_id for idx, m_id in enumerate(self.pivot.columns)}

        # 2. Subtract user means to center ratings (handles missing values as user average)
        self.user_means = self.pivot.mean(axis=1)
        pivot_demeaned = self.pivot.sub(self.user_means, axis=0).fillna(0.0)

        # 3. Perform SVD
        R_demeaned = pivot_demeaned.values
        # Ensure k is smaller than dimensions
        k = min(self.k, R_demeaned.shape[0] - 1, R_demeaned.shape[1] - 1)
        
        U, sigma, Vt = svds(R_demeaned, k=k)
        
        # 4. Reconstruct rating matrix
        sigma_diag = np.diag(sigma)
        predicted_ratings = np.dot(np.dot(U, sigma_diag), Vt) + self.user_means.values.reshape(-1, 1)
        
        self.preds_df = pd.DataFrame(
            predicted_ratings, 
            index=self.pivot.index, 
            columns=self.pivot.columns
        )

        # 5. Compute item similarities in the latent factor space (Vt.T represents item factors)
        # Vt is shape (k, items), so Vt.T is shape (items, k)
        item_factors = Vt.T
        self.item_latent_similarity = cosine_similarity(item_factors)
        
        print("[Collaborative] SVD training complete!")

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """
        Predicts the rating a user would give to a movie.
        Handles cold-start users and movies gracefully.
        """
        if not self.is_fitted():
            return self.global_mean

        # User cold start
        user_exists = user_id in self.preds_df.index
        # Movie cold start
        movie_exists = movie_id in self.preds_df.columns

        if not user_exists and not movie_exists:
            return self.global_mean
        elif not user_exists:
            # Fallback to movie mean in pivot
            movie_col = self.pivot[movie_id]
            return float(movie_col.mean()) if not movie_col.dropna().empty else self.global_mean
        elif not movie_exists:
            # Fallback to user mean
            return float(self.user_means.loc[user_id])

        # Normal prediction
        pred = float(self.preds_df.loc[user_id, movie_id])
        return clip_rating(pred)

    def _get_latent_explanation(self, user_id: int, target_movielens_id: int, ratings_df: pd.DataFrame, catalog_df: pd.DataFrame) -> str:
        """
        Finds the movie in the user's high-rating history that is closest in the latent factor
        space to the target movie, and builds an explanation string.
        """
        if target_movielens_id not in self.movie_id_to_idx:
            return "Recommended because users with similar tastes enjoyed this movie."

        target_idx = self.movie_id_to_idx[target_movielens_id]

        # Get user's ratings history where they rated >= 4.0
        user_history = ratings_df[(ratings_df["userId"] == user_id) & (ratings_df["rating"] >= 4.0)]
        if user_history.empty:
            return "Recommended based on similar user preferences."

        best_match_ml_id = None
        best_sim = -1.0

        for _, row in user_history.iterrows():
            history_ml_id = row["movieId"]
            if history_ml_id in self.movie_id_to_idx:
                hist_idx = self.movie_id_to_idx[history_ml_id]
                sim = self.item_latent_similarity[target_idx, hist_idx]
                if sim > best_sim:
                    best_sim = sim
                    best_match_ml_id = history_ml_id

        if best_match_ml_id is not None:
            # Find the title of the best match from our catalog
            match_movie = catalog_df[catalog_df["movielens_id"] == best_match_ml_id]
            if not match_movie.empty:
                title = match_movie.iloc[0]["title"]
                return f"Recommended because users who liked '{title}' (which you rated highly) also liked this movie."

        return "Recommended because users with similar tastes enjoyed this movie."

    def recommend_for_user(self, user_id: int, ratings_df: pd.DataFrame, catalog_df: pd.DataFrame, top_n: int = 10, lang_filter: str = None) -> list:
        """
        Recommends the top-N unseen movies for a user based on reconstructed SVD ratings.
        """
        if not self.is_fitted():
            return []

        # If user is a cold-start user, SVD cannot make personalized recommendations
        if user_id not in self.preds_df.index:
            print(f"[Collaborative] User {user_id} not found in training set. Cold-start fallback triggered.")
            return []

        # 1. Get predicted ratings for the user
        user_preds = self.preds_df.loc[user_id]

        # 2. Get movies already rated by the user to exclude them
        user_rated_movies = ratings_df[ratings_df["userId"] == user_id]["movieId"].tolist()

        # 3. Create a candidate list from our catalog
        # Filter catalog to only movies that have a valid movielens_id and have not been rated by this user
        candidates = catalog_df[
            catalog_df["movielens_id"].notna() & 
            (~catalog_df["movielens_id"].isin(user_rated_movies))
        ].copy()

        if candidates.empty:
            return []

        # 4. Map the SVD predictions to the candidates
        candidates["predicted_rating"] = candidates["movielens_id"].apply(
            lambda ml_id: user_preds.get(int(ml_id), self.global_mean)
        )

        # 5. Apply language filter if specified
        if lang_filter:
            candidates = candidates[candidates["original_language"] == lang_filter]

        # 6. Sort and get top-N
        candidates_sorted = candidates.sort_values(by="predicted_rating", ascending=False)
        top_candidates = candidates_sorted.head(top_n)

        recommendations = []
        for _, row in top_candidates.iterrows():
            rec_record = row.to_dict()
            
            # Map predictions to a recommendation score [0, 1] for uniformity
            score_normalized = (rec_record["predicted_rating"] - 0.5) / 4.5
            rec_record["recommendation_score"] = float(np.clip(score_normalized, 0.0, 1.0))

            # Generate explanation
            explanation = self._get_latent_explanation(
                user_id=user_id,
                target_movielens_id=int(row["movielens_id"]),
                ratings_df=ratings_df,
                catalog_df=catalog_df
            )
            rec_record["explanation"] = explanation
            recommendations.append(rec_record)

        return recommendations


def clip_rating(rating: float) -> float:
    """Clips rating to standard range [0.5, 5.0] in steps of 0.5."""
    val = np.clip(rating, 0.5, 5.0)
    return round(val * 2) / 2
