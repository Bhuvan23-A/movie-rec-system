import os
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class TraktClient:
    """
    Client for interacting with the Trakt.tv API.
    Pulls trending and popular movies using only the Trakt Client ID (no OAuth required for public endpoints).
    """
    def __init__(self):
        self.client_id = os.getenv("TRAKT_CLIENT_ID")
        self.base_url = "https://api.trakt.tv"
        self.headers = {
            "Content-Type": "application/json",
            "trakt-api-version": "2",
            "trakt-api-key": self.client_id
        }

    def is_configured(self) -> bool:
        """Checks if the Trakt Client ID is configured."""
        return bool(self.client_id)

    def get_trending_movies(self, limit: int = 50) -> list:
        """
        Fetches currently trending movies on Trakt.
        Returns a list of dicts with movie details, watchers, and IDs (including tmdb/imdb IDs).
        """
        if not self.is_configured():
            print("[Trakt] Client ID not found. Skipping trending movies.")
            return []

        url = f"{self.base_url}/movies/trending"
        params = {"limit": limit}
        try:
            response = requests.get(url, headers=self.headers, params=params, timeout=10)
            if response.status_code == 200:
                return response.json()
            else:
                print(f"[Trakt] Error fetching trending movies: Status {response.status_code}")
                return []
        except Exception as e:
            print(f"[Trakt] Exception fetching trending movies: {e}")
            return []

    def get_popular_movies(self, limit: int = 50) -> list:
        """
        Fetches currently popular movies on Trakt.
        """
        if not self.is_configured():
            print("[Trakt] Client ID not found. Skipping popular movies.")
            return []

        url = f"{self.base_url}/movies/popular"
        params = {"limit": limit}
        try:
            response = requests.get(url, headers=self.headers, params=params, timeout=10)
            if response.status_code == 200:
                return response.json()
            else:
                print(f"[Trakt] Error fetching popular movies: Status {response.status_code}")
                return []
        except Exception as e:
            print(f"[Trakt] Exception fetching popular movies: {e}")
            return []

    def get_trakt_popularity_signals(self) -> dict:
        """
        Retrieves a mapping of TMDB IDs to their popularity index (e.g. ranking or watchers).
        Used by the hybrid recommender to apply real-time popularity boosts.
        """
        signals = {}
        
        # 1. Fetch trending movies (assign higher weights based on watchers)
        trending = self.get_trending_movies(limit=100)
        for idx, item in enumerate(trending):
            movie_info = item.get("movie", {})
            tmdb_id = movie_info.get("ids", {}).get("tmdb")
            watchers = item.get("watchers", 0)
            if tmdb_id:
                # Store the rank and watchers
                signals[tmdb_id] = {
                    "is_trending": True,
                    "watchers": watchers,
                    "trending_rank": idx + 1,
                    "popularity_score": 1.0 - (idx / 100.0)  # [0, 1] normalized score
                }

        # 2. Fetch popular movies (assign base popularity weights)
        popular = self.get_popular_movies(limit=100)
        for idx, item in enumerate(popular):
            tmdb_id = item.get("ids", {}).get("tmdb")
            if tmdb_id:
                if tmdb_id in signals:
                    signals[tmdb_id]["is_popular"] = True
                    signals[tmdb_id]["popularity_score"] += 0.5  # Boost popular + trending
                else:
                    signals[tmdb_id] = {
                        "is_trending": False,
                        "is_popular": True,
                        "popularity_score": 0.5 - (idx / 200.0)  # [0, 0.5] normalized score
                    }
                    
        return signals
