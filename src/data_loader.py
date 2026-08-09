import os
import zipfile
import urllib.request
import pandas as pd
import numpy as np
import json
from src.tmdb_client import TMDBClient
from src.omdb_client import OMDbClient

class MovieDataLoader:
    """
    Coordinates downloading, unzipping, loading, and enriching the datasets.
    Creates a unified movie catalog containing both MovieLens history and enriched TMDB/OMDb data.
    """
    def __init__(self, data_dir: str = r"f:\Intern\movie_rec\data"):
        self.data_dir = data_dir
        self.ml_dir = os.path.join(data_dir, "ml-latest-small")
        self.enriched_path = os.path.join(data_dir, "movies_enriched.csv")
        self.zip_path = os.path.join(data_dir, "ml-latest-small.zip")
        self.zip_url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

    def download_and_extract(self):
        """Downloads MovieLens dataset and extracts it if not already present."""
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Download if zip doesn't exist
        if not os.path.exists(self.ml_dir):
            if not os.path.exists(self.zip_path):
                print(f"[DataLoader] Downloading MovieLens from {self.zip_url}...")
                urllib.request.urlretrieve(self.zip_url, self.zip_path)
                print("[DataLoader] Download complete!")

            print(f"[DataLoader] Extracting MovieLens to {self.data_dir}...")
            with zipfile.ZipFile(self.zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.data_dir)
            print("[DataLoader] Extraction complete!")

    def load_ratings(self) -> pd.DataFrame:
        """Loads ratings.csv from MovieLens."""
        self.download_and_extract()
        ratings_path = os.path.join(self.ml_dir, "ratings.csv")
        return pd.read_csv(ratings_path)

    def load_links(self) -> pd.DataFrame:
        """Loads links.csv from MovieLens."""
        self.download_and_extract()
        links_path = os.path.join(self.ml_dir, "links.csv")
        df = pd.read_csv(links_path)
        # Convert IDs to nullable integers (to prevent floats due to NaNs)
        df["tmdbId"] = pd.to_numeric(df["tmdbId"], errors="coerce").astype("Int64")
        df["imdbId"] = pd.to_numeric(df["imdbId"], errors="coerce").astype("Int64")
        return df

    def load_movielens_movies(self) -> pd.DataFrame:
        """Loads movies.csv from MovieLens."""
        self.download_and_extract()
        movies_path = os.path.join(self.ml_dir, "movies.csv")
        return pd.read_csv(movies_path)

    def get_or_create_movie_catalog(self, tmdb_client: TMDBClient, omdb_client: OMDbClient, force_rebuild: bool = False) -> pd.DataFrame:
        """
        Loads the enriched movie catalog from cache, or builds it from scratch by fetching details
        from TMDB and OMDb. Falls back gracefully to offline MovieLens if API keys are missing.
        """
        if os.path.exists(self.enriched_path) and not force_rebuild:
            print(f"[DataLoader] Loading enriched catalog from cache: {self.enriched_path}")
            df = pd.read_csv(self.enriched_path)
            # Fill NaNs for clean string operations
            df["overview"] = df["overview"].fillna("")
            df["genres"] = df["genres"].fillna("")
            df["cast"] = df["cast"].fillna("")
            return df

        # Ingestion step
        self.download_and_extract()
        links_df = self.load_links()
        ml_movies = self.load_movielens_movies()
        ratings_df = self.load_ratings()

        # Check configuration
        if not tmdb_client.is_configured():
            print("[DataLoader] TMDB API key is missing. Building offline fallback catalog from MovieLens...")
            return self._build_fallback_catalog(ml_movies, links_df)

        print("[DataLoader] Building enriched movie catalog from APIs. This might take 1-2 minutes...")
        
        # 1. Discover popular Indian and English movies from TMDB
        # We discover 3 pages for te, ta, hi, kn, ml, en = ~360 potential movies
        tmdb_records = tmdb_client.fetch_full_catalog(
            languages=["te", "ta", "hi", "kn", "ml", "en"],
            region="IN",
            pages_per_lang=3
        )
        
        # Create TMDB discovered DataFrame
        tmdb_df = pd.DataFrame(tmdb_records)

        # 2. To ensure collaborative filtering works, we MUST overlap with MovieLens!
        # Find the most rated movies in MovieLens
        top_ml_ids = ratings_df["movieId"].value_counts().head(400).index.tolist()
        
        # Map MovieLens ID to TMDB ID using links
        top_links = links_df[links_df["movieId"].isin(top_ml_ids)]
        top_tmdb_ids = top_links["tmdbId"].dropna().tolist()

        # Fetch detailed metadata for these MovieLens movies
        print(f"[DataLoader] Fetching details for {len(top_tmdb_ids)} popular MovieLens movies to ensure SVD overlap...")
        ml_records = []
        for idx, tid in enumerate(top_tmdb_ids):
            # Skip if already in discovered catalog
            if len(tmdb_df) > 0 and tid in tmdb_df["tmdb_id"].values:
                continue
            
            details = tmdb_client.get_movie_details(int(tid))
            if details:
                genres = [g.get("name") for g in details.get("genres", [])]
                credits = details.get("credits", {})
                cast_list = [member.get("name") for member in credits.get("cast", [])[:5]]
                
                ml_records.append({
                    "tmdb_id": tid,
                    "imdb_id": details.get("imdb_id"),
                    "title": details.get("title"),
                    "original_title": details.get("original_title"),
                    "original_language": details.get("original_language"),
                    "genres": genres,
                    "overview": details.get("overview"),
                    "release_date": details.get("release_date"),
                    "poster_path": details.get("poster_path"),
                    "vote_average": details.get("vote_average"),
                    "vote_count": details.get("vote_count"),
                    "cast": cast_list
                })

        # Combine TMDB discovered and MovieLens overlap movies
        combined_records = tmdb_records + ml_records
        catalog_df = pd.DataFrame(combined_records)
        
        if len(catalog_df) == 0:
            print("[DataLoader] API fetch returned no movies. Falling back to offline...")
            return self._build_fallback_catalog(ml_movies, links_df)

        # Remove duplicate TMDB IDs
        catalog_df = catalog_df.drop_duplicates(subset=["tmdb_id"])

        # 3. Enrich with OMDb API ratings (Rotten Tomatoes, Metascore)
        print("[DataLoader] Enriching catalog with OMDb API ratings (checking local cache first)...")
        rt_scores = []
        metascores = []
        imdb_ratings = []

        for imdb_id in catalog_df["imdb_id"]:
            # Format: 'tt1234567' - TMDB returns this, but some might be empty
            if pd.isna(imdb_id) or not imdb_id:
                rt_scores.append(None)
                metascores.append(None)
                imdb_ratings.append(None)
                continue

            ratings = omdb_client.get_ratings(str(imdb_id))
            rt_scores.append(ratings.get("rotten_tomatoes"))
            metascores.append(ratings.get("metascore"))
            imdb_ratings.append(ratings.get("imdb_rating"))

        catalog_df["rotten_tomatoes"] = rt_scores
        catalog_df["metascore"] = metascores
        catalog_df["imdb_rating"] = imdb_ratings

        # 4. Map MovieLens MovieId back to our catalog for collaborative filtering
        # We can map by matching tmdb_id to tmdbId in links_df
        links_map = links_df.dropna(subset=["tmdbId"]).set_index("tmdbId")["movieId"].to_dict()
        catalog_df["movielens_id"] = catalog_df["tmdb_id"].map(links_map).astype("Int64")

        # Clean list representations for file saving (convert to pipe-separated strings)
        catalog_df["genres"] = catalog_df["genres"].apply(lambda x: "|".join(x) if isinstance(x, list) else x)
        catalog_df["cast"] = catalog_df["cast"].apply(lambda x: "|".join(x) if isinstance(x, list) else x)

        # Save to CSV
        os.makedirs(os.path.dirname(self.enriched_path), exist_ok=True)
        catalog_df.to_csv(self.enriched_path, index=False)
        print(f"[DataLoader] Catalog built successfully and saved to: {self.enriched_path}")

        # Fill NaNs for clean string operations
        catalog_df["overview"] = catalog_df["overview"].fillna("")
        catalog_df["genres"] = catalog_df["genres"].fillna("")
        catalog_df["cast"] = catalog_df["cast"].fillna("")
        
        return catalog_df

    def _build_fallback_catalog(self, ml_movies: pd.DataFrame, links_df: pd.DataFrame) -> pd.DataFrame:
        """
        Creates a basic offline movie catalog from local MovieLens files when API keys are not available.
        """
        print("[DataLoader] Building fallback catalog using local MovieLens files...")
        
        # Merge movies and links
        merged = pd.merge(ml_movies, links_df, on="movieId", how="left")
        
        # Clean title (extract year if possible, but keep title)
        merged["tmdb_id"] = merged["tmdbId"].fillna(-1).astype(int)
        merged["imdb_id"] = merged["imdbId"].apply(lambda x: f"tt{int(x):07d}" if not pd.isna(x) else "")
        merged["movielens_id"] = merged["movieId"]
        merged["original_title"] = merged["title"]
        merged["original_language"] = "en"  # MovieLens small is primarily English
        merged["overview"] = "Plot overview unavailable in offline mode. Enrich with TMDB API key."
        merged["release_date"] = ""
        merged["poster_path"] = ""
        
        # Average ratings to simulate TMDB vote_average
        ratings_df = self.load_ratings()
        avg_ratings = ratings_df.groupby("movieId")["rating"].agg(["mean", "count"])
        
        merged = merged.join(avg_ratings, on="movieId", how="left")
        merged["vote_average"] = (merged["mean"] * 2).fillna(0.0)  # Map [0, 5] ratings to [0, 10]
        merged["vote_count"] = merged["count"].fillna(0).astype(int)
        
        # Drop temporary columns
        merged = merged.drop(columns=["movieId", "imdbId", "tmdbId", "mean", "count"])
        
        # Fill missing ratings and OMDb columns
        merged["rotten_tomatoes"] = np.nan
        merged["metascore"] = np.nan
        merged["imdb_rating"] = np.nan
        merged["cast"] = ""

        # Save fallback to cache path
        os.makedirs(os.path.dirname(self.enriched_path), exist_ok=True)
        merged.to_csv(self.enriched_path, index=False)
        print(f"[DataLoader] Fallback catalog saved to: {self.enriched_path}")

        # Fill NaNs for clean string operations
        merged["overview"] = merged["overview"].fillna("")
        merged["genres"] = merged["genres"].fillna("")
        merged["cast"] = merged["cast"].fillna("")
        
        return merged

    def load_imdb_tsv_supplementary(self, imdb_id: str) -> dict:
        """
        [Optional/Pluggable Interface]
        Shows how one would cross-reference movie IMDB IDs into IMDb's free non-commercial TSV datasets
        (e.g., title.principals.tsv or title.akas.tsv) if downloaded locally.
        Since downloading >1GB TSV files is impractical for a lightweight app, this remains as an
        offline template/demonstration method.
        """
        # In a real environment with downloaded TSV datasets:
        # tsv_path = "data/title.akas.tsv"
        # Since we pull credits and titles natively from TMDB, we document this approach here.
        print(f"[IMDb TSV] Pluggable call triggered for IMDb ID: {imdb_id}")
        return {
            "crew_director": "Fetched via TMDB client",
            "alternate_titles": "Fetched via TMDB client",
            "imdb_tsv_status": "Simulated/Optional"
        }
