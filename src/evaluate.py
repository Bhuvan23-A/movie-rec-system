import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.hybrid import HybridRecommender

class RecommenderEvaluator:
    """
    Evaluation suite for comparing Recommender systems.
    Computes Rating prediction metrics (RMSE, MAE) and Ranking metrics (Precision@K, Recall@K, NDCG@K).
    """
    def __init__(self, ratings_df: pd.DataFrame, catalog_df: pd.DataFrame):
        self.ratings_df = ratings_df.copy()
        self.catalog_df = catalog_df.copy()
        self.train_ratings = None
        self.test_ratings = None
        
        # Split ratings (80% train, 20% test)
        self._split_data()

    def _split_data(self):
        """Splits the rating matrix into 80/20 train/test split."""
        self.train_ratings, self.test_ratings = train_test_split(
            self.ratings_df, 
            test_size=0.2, 
            random_state=42
        )

    def evaluate_all(self, k: int = 10, sample_users: int = 100) -> pd.DataFrame:
        """
        Runs evaluation for:
        1. Popularity Baseline
        2. Content-Based Filtering
        3. SVD Collaborative Filtering
        4. Hybrid Recommender (50/50 weighting)
        
        Returns a pandas DataFrame comparing their metrics.
        """
        # Train model instances on the train ratings
        print("[Evaluator] Training models for evaluation...")
        
        # 1. Train Collaborative SVD
        collab_model = CollaborativeRecommender(k=20)
        collab_model.fit(self.train_ratings)
        
        # 2. Train Content model
        content_model = ContentBasedRecommender(self.catalog_df)
        content_model.fit()
        
        # 3. Create Hybrid model
        hybrid_model = HybridRecommender(content_model, collab_model)
        
        results = []

        # List of models to evaluate
        models = {
            "Popularity (Baseline)": ("popularity", None),
            "Content-Based": ("content", content_model),
            "Collaborative (SVD)": ("collaborative", collab_model),
            "Hybrid (50/50)": ("hybrid", hybrid_model)
        }

        for name, (m_type, model_inst) in models.items():
            print(f"[Evaluator] Evaluating: {name}...")
            
            # Compute RMSE & MAE
            rmse, mae = self._compute_rating_metrics(m_type, model_inst)
            
            # Compute Precision, Recall, NDCG (using sample_users to optimize runtime)
            precision, recall, ndcg = self._compute_ranking_metrics(m_type, model_inst, k, sample_users)
            
            results.append({
                "Model": name,
                "RMSE": f"{rmse:.4f}" if rmse is not None else "N/A",
                "MAE": f"{mae:.4f}" if mae is not None else "N/A",
                f"Precision@{k}": f"{precision:.4f}",
                f"Recall@{k}": f"{recall:.4f}",
                f"NDCG@{k}": f"{ndcg:.4f}"
            })

        return pd.DataFrame(results)

    def _compute_rating_metrics(self, m_type: str, model) -> tuple:
        """Computes RMSE and MAE for rating prediction on the test set."""
        if m_type == "popularity":
            # Popularity baseline rating prediction is simply the global mean rating
            global_mean = self.train_ratings["rating"].mean()
            preds = np.full(len(self.test_ratings), global_mean)
            actuals = self.test_ratings["rating"].values
            return (
                np.sqrt(mean_squared_error(actuals, preds)),
                mean_absolute_error(actuals, preds)
            )
            
        elif m_type == "collaborative":
            preds = []
            actuals = []
            for _, row in self.test_ratings.iterrows():
                u = int(row["userId"])
                m = int(row["movieId"])
                actuals.append(row["rating"])
                preds.append(model.predict_rating(u, m))
            return (
                np.sqrt(mean_squared_error(actuals, preds)),
                mean_absolute_error(actuals, preds)
            )
            
        elif m_type == "content":
            # For Content rating prediction, we estimate as user similarity-weighted average
            # (To make it fast, we only evaluate on a random sample of 2000 test ratings)
            test_sample = self.test_ratings.sample(n=min(2000, len(self.test_ratings)), random_state=42)
            preds = []
            actuals = []
            
            # Map MovieLens ID -> TMDB Index
            ml_to_idx = {
                row["movielens_id"]: idx 
                for idx, row in model.catalog_df.iterrows() 
                if not pd.isna(row["movielens_id"])
            }
            
            for _, row in test_sample.iterrows():
                u = int(row["userId"])
                m_target = int(row["movieId"])
                
                # If target movie not in our catalog, skip or use global mean
                if m_target not in ml_to_idx:
                    continue
                
                target_idx = ml_to_idx[m_target]
                
                # Get user's training history
                user_train = self.train_ratings[self.train_ratings["userId"] == u]
                if user_train.empty:
                    # User cold start, predict global mean
                    preds.append(self.train_ratings["rating"].mean())
                    actuals.append(row["rating"])
                    continue
                
                weighted_rating_sum = 0.0
                similarity_sum = 0.0
                
                for _, hist_row in user_train.iterrows():
                    m_hist = int(hist_row["movieId"])
                    if m_hist in ml_to_idx:
                        hist_idx = ml_to_idx[m_hist]
                        sim = model.similarity_matrix[target_idx, hist_idx]
                        
                        # Only use positive similarities
                        if sim > 0:
                            weighted_rating_sum += sim * hist_row["rating"]
                            similarity_sum += sim
                            
                if similarity_sum > 0:
                    pred = weighted_rating_sum / similarity_sum
                else:
                    pred = user_train["rating"].mean()
                    
                preds.append(np.clip(pred, 0.5, 5.0))
                actuals.append(row["rating"])
                
            return (
                np.sqrt(mean_squared_error(actuals, preds)),
                mean_absolute_error(actuals, preds)
            )
            
        elif m_type == "hybrid":
            # Hybrid rating prediction (50% SVD + 50% Content)
            collab_model = model.collaborative_model
            content_model = model.content_model
            
            test_sample = self.test_ratings.sample(n=min(2000, len(self.test_ratings)), random_state=42)
            preds = []
            actuals = []
            
            ml_to_idx = {
                row["movielens_id"]: idx 
                for idx, row in content_model.catalog_df.iterrows() 
                if not pd.isna(row["movielens_id"])
            }
            
            for _, row in test_sample.iterrows():
                u = int(row["userId"])
                m = int(row["movieId"])
                
                # Predict SVD
                collab_pred = collab_model.predict_rating(u, m)
                
                # Predict Content
                content_pred = collab_model.global_mean
                if m in ml_to_idx:
                    target_idx = ml_to_idx[m]
                    user_train = self.train_ratings[self.train_ratings["userId"] == u]
                    if not user_train.empty:
                        weighted_sum = 0.0
                        sim_sum = 0.0
                        for _, hist_row in user_train.iterrows():
                            m_hist = int(hist_row["movieId"])
                            if m_hist in ml_to_idx:
                                hist_idx = ml_to_idx[m_hist]
                                sim = content_model.similarity_matrix[target_idx, hist_idx]
                                if sim > 0:
                                    weighted_sum += sim * hist_row["rating"]
                                    sim_sum += sim
                        if sim_sum > 0:
                            content_pred = weighted_sum / sim_sum
                        else:
                            content_pred = user_train["rating"].mean()
                            
                # Hybrid (50/50 combination)
                pred = 0.5 * collab_pred + 0.5 * content_pred
                preds.append(np.clip(pred, 0.5, 5.0))
                actuals.append(row["rating"])
                
            return (
                np.sqrt(mean_squared_error(actuals, preds)),
                mean_absolute_error(actuals, preds)
            )

        return None, None

    def _compute_ranking_metrics(self, m_type: str, model, k: int, sample_users: int) -> tuple:
        """
        Computes ranking metrics (Precision@K, Recall@K, NDCG@K) for test users.
        Relevance is defined as rating >= 3.5 in the test set.
        """
        # Select active test users who have at least one high-rated movie (>=3.5) in the test set
        test_high = self.test_ratings[self.test_ratings["rating"] >= 3.5]
        active_users = test_high["userId"].unique().tolist()
        
        # Sample users to limit runtime
        np.random.seed(42)
        sampled_users = np.random.choice(active_users, min(sample_users, len(active_users)), replace=False)
        
        precisions = []
        recalls = []
        ndcgs = []

        # Catalog mapper for IDs
        ml_to_tmdb = self.catalog_df[self.catalog_df["movielens_id"].notna()].set_index("movielens_id")["tmdb_id"].to_dict()
        
        for u in sampled_users:
            # 1. Get user's actual ratings in the test set
            user_test = self.test_ratings[self.test_ratings["userId"] == u]
            
            # Map movie IDs to catalog to ensure we only rank items in our active catalog
            user_test = user_test[user_test["movieId"].isin(ml_to_tmdb.keys())]
            if user_test.empty:
                continue

            # Relevant items are those with true rating >= 3.5
            user_test = user_test.copy()
            user_test["relevant"] = user_test["rating"] >= 3.5
            num_relevant = user_test["relevant"].sum()
            if num_relevant == 0:
                continue

            # 2. Get predictions/scores for all test items
            test_movie_ids = user_test["movieId"].tolist()
            scores = []
            
            if m_type == "popularity":
                # Popularity baseline ranks by overall popularity in training ratings
                train_counts = self.train_ratings.groupby("movieId")["rating"].count().to_dict()
                scores = [train_counts.get(m_id, 0) for m_id in test_movie_ids]
                
            elif m_type == "collaborative":
                scores = [model.predict_rating(u, m_id) for m_id in test_movie_ids]
                
            elif m_type == "content":
                # User content profile cosine similarity score
                content_recs = model.recommend_for_user(u, self.train_ratings, len(self.catalog_df))
                rec_scores = {rec["movielens_id"]: rec["recommendation_score"] for rec in content_recs if rec.get("movielens_id")}
                scores = [rec_scores.get(m_id, 0.0) for m_id in test_movie_ids]
                
            elif m_type == "hybrid":
                # Hybrid scores (50% SVD + 50% Content score)
                collab_recs = model.collaborative_model.recommend_for_user(u, self.train_ratings, self.catalog_df, len(self.catalog_df))
                collab_scores = {rec["movielens_id"]: rec["recommendation_score"] for rec in collab_recs if rec.get("movielens_id")}
                
                content_recs = model.content_model.recommend_for_user(u, self.train_ratings, len(self.catalog_df))
                content_scores = {rec["movielens_id"]: rec["recommendation_score"] for rec in content_recs if rec.get("movielens_id")}
                
                scores = []
                for m_id in test_movie_ids:
                    s_c = content_scores.get(m_id, 0.0)
                    s_svd = collab_scores.get(m_id, 0.0)
                    scores.append(0.5 * s_svd + 0.5 * s_c)

            # 3. Sort movies based on predicted scores
            user_test["pred_score"] = scores
            ranked_movies = user_test.sort_values(by="pred_score", ascending=False).head(k)
            
            # 4. Compute metrics
            hits = ranked_movies["relevant"].sum()
            
            # Precision@K
            p_k = hits / k
            precisions.append(p_k)
            
            # Recall@K
            r_k = hits / num_relevant
            recalls.append(r_k)
            
            # NDCG@K
            dcg = 0.0
            for idx, rel in enumerate(ranked_movies["relevant"]):
                if rel:
                    dcg += 1.0 / np.log2(idx + 2)
            
            # Ideal DCG (if all relevant items were ranked at the top)
            idcg = 0.0
            for idx in range(min(k, int(num_relevant))):
                idcg += 1.0 / np.log2(idx + 2)
                
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        return (
            np.mean(precisions) if precisions else 0.0,
            np.mean(recalls) if recalls else 0.0,
            np.mean(ndcgs) if ndcgs else 0.0
        )
