import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentBasedRecommender:
    """
    Content-Based Recommendation Engine.
    Uses TF-IDF Vectorization and Cosine Similarity on genres, plot summaries, and cast.
    Supports item-to-item recommendations, user-profile-based recommendations, and language filtering.
    """
    def __init__(self, catalog_df: pd.DataFrame):
        self.catalog_df = catalog_df.copy()
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self.tfidf_matrix = None
        self.similarity_matrix = None
        
        # Prepare movie IDs index mapping
        self.catalog_df = self.catalog_df.reset_index(drop=True)
        self.tmdb_to_idx = {row["tmdb_id"]: idx for idx, row in self.catalog_df.iterrows()}

    def _prepare_content_features(self) -> pd.Series:
        """
        Combines genres, overview, and cast into a single text profile per movie.
        Defensively ignores placeholder plots in offline fallback mode.
        """
        combined_features = []
        for _, row in self.catalog_df.iterrows():
            genres = str(row.get("genres", "")).replace("|", " ")
            cast = str(row.get("cast", "")).replace("|", " ")
            overview = str(row.get("overview", ""))
            
            # Avoid learning on offline fallback text
            if "Plot overview unavailable in offline mode" in overview:
                overview = ""
                
            # Concatenate features
            movie_profile = f"{genres} {genres} {overview} {cast}"  # Double-weight genres for stronger signal
            combined_features.append(movie_profile)
            
        return pd.Series(combined_features)

    def fit(self):
        """Fits TF-IDF vectorizer and calculates item cosine similarity matrix."""
        print("[ContentBased] Extracting features and fitting TF-IDF...")
        content_corpus = self._prepare_content_features()
        self.tfidf_matrix = self.vectorizer.fit_transform(content_corpus)
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        print("[ContentBased] Fitting complete!")

    def _generate_explanation(self, source_movie: pd.Series, target_movie: pd.Series) -> str:
        """Generates a human-readable explanation of why a movie was recommended."""
        # Parse genres and cast back into sets
        source_genres = set(str(source_movie.get("genres", "")).split("|"))
        target_genres = set(str(target_movie.get("genres", "")).split("|"))
        
        source_cast = set(str(source_movie.get("cast", "")).split("|")) if source_movie.get("cast") else set()
        target_cast = set(str(target_movie.get("cast", "")).split("|")) if target_movie.get("cast") else set()
        
        common_genres = source_genres.intersection(target_genres)
        common_cast = source_cast.intersection(target_cast)
        
        # Clean empty strings
        common_genres = {g for g in common_genres if g}
        common_cast = {c for c in common_cast if c}

        reasons = []
        if common_genres:
            reasons.append(f"shares genres ({', '.join(list(common_genres)[:3])})")
        if common_cast:
            reasons.append(f"features matching cast members ({', '.join(list(common_cast)[:2])})")
            
        if reasons:
            return f"Recommended because it {' and '.join(reasons)} with '{source_movie['title']}'."
        else:
            return f"Recommended based on similar thematic elements and plot keywords as '{source_movie['title']}'."

    def recommend_similar_movies(self, tmdb_id: int, top_n: int = 10, lang_filter: str = None) -> list:
        """
        Given a TMDB movie ID, returns the top-N most similar movies.
        Includes a similarity score and explanation.
        """
        if tmdb_id not in self.tmdb_to_idx:
            print(f"[ContentBased] Movie TMDB ID {tmdb_id} not found in catalog.")
            return []

        idx = self.tmdb_to_idx[tmdb_id]
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        
        # Sort by similarity descending
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        source_movie = self.catalog_df.iloc[idx]
        recommendations = []
        
        for item_idx, score in sim_scores:
            if item_idx == idx:
                continue  # Skip query movie itself
                
            candidate = self.catalog_df.iloc[item_idx]
            
            # Apply language filter
            if lang_filter and candidate.get("original_language") != lang_filter:
                continue
                
            explanation = self._generate_explanation(source_movie, candidate)
            
            rec_record = candidate.to_dict()
            rec_record["recommendation_score"] = float(score)
            rec_record["explanation"] = explanation
            
            recommendations.append(rec_record)
            if len(recommendations) >= top_n:
                break
                
        return recommendations

    def recommend_for_user(self, user_id: int, ratings_df: pd.DataFrame, top_n: int = 10, lang_filter: str = None) -> list:
        """
        Recommends movies to a user by building a user profile vector from their highly rated movies.
        """
        # Find movies rated by this user
        user_ratings = ratings_df[ratings_df["userId"] == user_id]
        if user_ratings.empty:
            # Cold-start user! No ratings history.
            return []

        # Map MovieLens movie ID to TMDB index
        user_ratings = user_ratings.copy()
        
        # We need to find the movielens_id in our catalog to map correctly
        # Create a mapping from MovieLens ID -> index
        ml_to_idx = {row["movielens_id"]: idx for idx, row in self.catalog_df.iterrows() if not pd.isna(row["movielens_id"])}
        
        user_profile_vector = np.zeros(self.tfidf_matrix.shape[1])
        rated_indices = []
        weight_sum = 0.0

        # Filter to only highly rated movies (rating >= 3.5)
        highly_rated = user_ratings[user_ratings["rating"] >= 3.5]
        
        # If no highly rated movies, use all user ratings
        movies_to_use = highly_rated if not highly_rated.empty else user_ratings

        for _, row in movies_to_use.iterrows():
            ml_id = row["movieId"]
            rating = row["rating"]
            if ml_id in ml_to_idx:
                idx = ml_to_idx[ml_id]
                rated_indices.append(idx)
                
                # Weight by how much the user liked it (centered around average rating)
                weight = rating - 2.5
                user_profile_vector += self.tfidf_matrix[idx].toarray()[0] * weight
                weight_sum += weight

        # If we couldn't match any rated movies to catalog, fallback
        if len(rated_indices) == 0 or weight_sum == 0.0:
            return []

        # Normalize the user profile vector
        user_profile_vector /= weight_sum

        # Calculate cosine similarity of user profile with all movies in catalog
        similarities = cosine_similarity(user_profile_vector.reshape(1, -1), self.tfidf_matrix)[0]
        sim_scores = list(enumerate(similarities))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        # Get the user's top rated movie to use for explanation helper
        top_user_movie_idx = None
        if not highly_rated.empty:
            top_ml_id = highly_rated.sort_values(by="rating", ascending=False).iloc[0]["movieId"]
            top_user_movie_idx = ml_to_idx.get(top_ml_id)

        recommendations = []
        for item_idx, score in sim_scores:
            if item_idx in rated_indices:
                continue  # Skip movies user has already rated

            candidate = self.catalog_df.iloc[item_idx]

            # Apply language filter
            if lang_filter and candidate.get("original_language") != lang_filter:
                continue

            # Generate explanation based on the user's favorite movie
            if top_user_movie_idx is not None:
                fav_movie = self.catalog_df.iloc[top_user_movie_idx]
                explanation = self._generate_explanation(fav_movie, candidate)
                explanation = explanation.replace("Recommended because it", "Recommended because you liked the genres/cast of " + fav_movie["title"] + ", and this movie")
            else:
                explanation = "Recommended based on matching your historical genre preferences."

            rec_record = candidate.to_dict()
            rec_record["recommendation_score"] = float(score)
            rec_record["explanation"] = explanation

            recommendations.append(rec_record)
            if len(recommendations) >= top_n:
                break

        return recommendations
