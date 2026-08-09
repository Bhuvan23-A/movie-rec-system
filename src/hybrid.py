import pandas as pd
import numpy as np
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.tmdb_client import TMDBClient
from src.letterboxd_client import LetterboxdClient

class HybridRecommender:
    """
    Hybrid Recommendation Engine.
    Combines Content-Based similarity scores and SVD Collaborative Filtering predictions.
    Supports user and movie cold-start fallbacks, language filters, and real-time re-ranking
    using critics reviews (OMDb), trending stats (Trakt), and social signals (Letterboxd).
    """
    def __init__(self, 
                 content_model: ContentBasedRecommender, 
                 collaborative_model: CollaborativeRecommender,
                 tmdb_client: TMDBClient = None,
                 letterboxd_client: LetterboxdClient = None):
        self.content_model = content_model
        self.collaborative_model = collaborative_model
        self.tmdb_client = tmdb_client
        self.letterboxd_client = letterboxd_client

    def recommend_popularity(self, catalog_df: pd.DataFrame, top_n: int = 10, lang_filter: str = None) -> list:
        """
        [Cold-Start Fallback]
        Recommends popular movies based on a weighted combination of TMDB average rating and vote counts.
        Formula: score = vote_average * log10(vote_count + 1)
        """
        df = catalog_df.copy()
        
        # Calculate popularity score
        df["popularity_score"] = df["vote_average"] * np.log10(df["vote_count"] + 1)
        
        # Apply language filter
        if lang_filter:
            df = df[df["original_language"] == lang_filter]
            
        top_popular = df.sort_values(by="popularity_score", ascending=False).head(top_n)
        
        recommendations = []
        for _, row in top_popular.iterrows():
            rec = row.to_dict()
            # Normalize score to [0, 1] for display
            max_possible = 10.0 * np.log10(100000 + 1) # Arbitrary normalization ceiling
            norm_score = rec["popularity_score"] / max_possible
            rec["recommendation_score"] = float(np.clip(norm_score, 0.0, 1.0))
            rec["explanation"] = "Recommended because it is highly popular among viewers globally."
            recommendations.append(rec)
            
        return recommendations

    def recommend_for_user(self, 
                           user_id: int, 
                           ratings_df: pd.DataFrame, 
                           catalog_df: pd.DataFrame, 
                           top_n: int = 10, 
                           collaborative_weight: float = 0.5, 
                           lang_filter: str = None,
                           apply_critics_boost: bool = False,
                           apply_trending_boost: bool = False,
                           apply_letterboxd_boost: bool = False) -> list:
        """
        Main recommendation pipeline.
        Calculates hybrid scores for unrated movies, applies re-ranking boosts, and handles cold-starts.
        """
        # 1. Cold-start user detection: user is not in historical ratings
        user_rated = ratings_df[ratings_df["userId"] == user_id]
        if user_rated.empty:
            print(f"[Hybrid] Cold-start user detected for ID {user_id}. Using popularity fallback.")
            return self.recommend_popularity(catalog_df, top_n=top_n, lang_filter=lang_filter)

        # 2. Get base recommendations from Content model
        # We fetch scores for all items in the catalog to merge
        content_recs = self.content_model.recommend_for_user(
            user_id=user_id, 
            ratings_df=ratings_df, 
            top_n=len(catalog_df), 
            lang_filter=None
        )
        content_scores = {item["tmdb_id"]: item["recommendation_score"] for item in content_recs}
        content_exps = {item["tmdb_id"]: item["explanation"] for item in content_recs}

        # 3. Get base recommendations from Collaborative model
        collab_scores = {}
        collab_exps = {}
        if self.collaborative_model.is_fitted():
            collab_recs = self.collaborative_model.recommend_for_user(
                user_id=user_id, 
                ratings_df=ratings_df, 
                catalog_df=catalog_df, 
                top_n=len(catalog_df), 
                lang_filter=None
            )
            collab_scores = {item["tmdb_id"]: item["recommendation_score"] for item in collab_recs}
            collab_exps = {item["tmdb_id"]: item["explanation"] for item in collab_recs}

        # 4. Fetch TMDB trending/popularity signals if enabled
        trending_signals = {}
        if apply_trending_boost and self.tmdb_client and self.tmdb_client.is_configured():
            trending_signals = self.tmdb_client.get_popularity_signals()

        # 5. Get list of movies user has already rated to filter them
        user_rated_movies = user_rated["movieId"].tolist()
        
        # Map MovieLens IDs to our catalog
        ml_to_tmdb = catalog_df[catalog_df["movielens_id"].notna()].set_index("movielens_id")["tmdb_id"].to_dict()
        user_rated_tmdb_ids = {ml_to_tmdb[ml_id] for ml_id in user_rated_movies if ml_id in ml_to_tmdb}

        # 6. Calculate hybrid score for each movie in catalog
        hybrid_candidates = []
        for _, row in catalog_df.iterrows():
            tmdb_id = row["tmdb_id"]
            
            # Skip if user already rated it
            if tmdb_id in user_rated_tmdb_ids:
                continue

            content_score = content_scores.get(tmdb_id, 0.0)
            collab_score = collab_scores.get(tmdb_id, None)

            # Determine base score and explanation
            # Switching fallback: if SVD score is missing (cold-start movie), rely entirely on Content-Based
            if collab_score is not None:
                base_score = (collaborative_weight * collab_score) + ((1.0 - collaborative_weight) * content_score)
                # Composite explanation
                collab_part = collab_exps.get(tmdb_id, "Highly rated by users like you.")
                content_part = content_exps.get(tmdb_id, "Shares similar genres.")
                explanation = f"{collab_part} It also fits your genre profile: {content_part.replace('Recommended because you liked the genres/cast of ', 'similar to ')}"
            else:
                # Movie is new/cold-start to collaborative SVD, fall back to pure content
                base_score = content_score
                explanation = content_exps.get(tmdb_id, "Recommended based on matching your genre preferences.")
                explanation = f"[New Movie Focus] {explanation}"

            # Apply OMDb Critic Boost if requested
            boost_details = []
            final_score = base_score

            if apply_critics_boost:
                rt = row.get("rotten_tomatoes")
                meta = row.get("metascore")
                critic_score = []
                if pd.notna(rt) and rt is not None:
                    critic_score.append(float(rt) / 100.0)
                if pd.notna(meta) and meta is not None:
                    critic_score.append(float(meta) / 100.0)
                
                if critic_score:
                    # Boost score by up to +0.15 based on critical average rating
                    avg_critic = np.mean(critic_score)
                    if avg_critic >= 0.75:
                        critic_boost = 0.15 * avg_critic
                        final_score += critic_boost
                        boost_details.append(f"critic favorite (RT/Metascore avg: {int(avg_critic * 100)}%)")

            # Apply TMDB Trending Boost if requested
            if apply_trending_boost and tmdb_id in trending_signals:
                trending_score = trending_signals[tmdb_id].get("popularity_score", 0.0)
                trending_boost = 0.10 * trending_score
                final_score += trending_boost
                boost_details.append("currently trending on TMDB")

            # Apply Letterboxd Social Boost if requested
            if apply_letterboxd_boost and self.letterboxd_client:
                # Retrieve (possibly mock) Letterboxd signals
                lb_signals = self.letterboxd_client.get_social_signals(
                    title=row["title"],
                    tmdb_popularity=float(row.get("vote_count", 0.0) / 10.0),
                    vote_average=float(row.get("vote_average", 7.0))
                )
                wl_count = lb_signals.get("watchlist_count", 0)
                # Normalize boost: up to +0.05 for highly watchlisted films
                lb_boost = 0.05 * min(wl_count / 20000.0, 1.0)
                final_score += lb_boost
                boost_details.append(f"popular on Letterboxd ({wl_count:,} watchlists)")

            # Append boost notices to the explanation
            if boost_details:
                explanation += f" Boosted because it is a {' and '.join(boost_details)}."

            candidate_rec = row.to_dict()
            candidate_rec["recommendation_score"] = float(np.clip(final_score, 0.0, 1.0))
            candidate_rec["explanation"] = explanation
            hybrid_candidates.append(candidate_rec)

        # 7. Apply language filter
        if lang_filter:
            hybrid_candidates = [item for item in hybrid_candidates if item.get("original_language") == lang_filter]

        # 8. Sort and slice top-N
        hybrid_candidates = sorted(hybrid_candidates, key=lambda x: x["recommendation_score"], reverse=True)
        return hybrid_candidates[:top_n]
