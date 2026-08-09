import os
import json
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class OMDbClient:
    """
    Client for interacting with the OMDb API.
    Fetches ratings (Rotten Tomatoes, Metascore, IMDb) and implements local caching to limit API hits.
    """
    def __init__(self, cache_path: str = r"f:\Intern\movie_rec\data\omdb_cache.json"):
        self.api_key = os.getenv("OMDB_API_KEY")
        self.base_url = "http://www.omdbapi.com/"
        self.cache_path = cache_path
        self.cache = self._load_cache()

    def is_configured(self) -> bool:
        """Checks if the API key is configured."""
        return bool(self.api_key)

    def _load_cache(self) -> dict:
        """Loads cached OMDb responses from local storage."""
        if os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[OMDb] Warning: Error reading cache file: {e}. Reinitializing empty cache.")
                return {}
        return {}

    def _save_cache(self):
        """Saves current cache state to local storage."""
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        try:
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"[OMDb] Error saving cache to file: {e}")

    def get_ratings(self, imdb_id: str) -> dict:
        """
        Fetches movie ratings (Rotten Tomatoes, Metascore, IMDb Rating) for a given IMDb ID.
        Checks local cache first before making an HTTP request.
        """
        if not imdb_id:
            return {"rotten_tomatoes": None, "metascore": None, "imdb_rating": None}

        # Check cache first
        if imdb_id in self.cache:
            return self.cache[imdb_id]

        # If not configured, return empty
        if not self.is_configured():
            return {"rotten_tomatoes": None, "metascore": None, "imdb_rating": None}

        params = {
            "apikey": self.api_key,
            "i": imdb_id
        }
        
        ratings_data = {"rotten_tomatoes": None, "metascore": None, "imdb_rating": None}
        
        try:
            response = requests.get(self.base_url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get("Response") == "True":
                    # 1. Extract Rotten Tomatoes Score
                    rt_score = None
                    for rating in data.get("Ratings", []):
                        if rating.get("Source") == "Rotten Tomatoes":
                            val = rating.get("Value", "").replace("%", "")
                            try:
                                rt_score = int(val)
                            except ValueError:
                                pass
                            break
                    ratings_data["rotten_tomatoes"] = rt_score

                    # 2. Extract Metascore
                    meta = data.get("Metascore")
                    if meta and meta != "N/A":
                        try:
                            ratings_data["metascore"] = int(meta)
                        except ValueError:
                            pass

                    # 3. Extract IMDb Rating
                    imdb_rating = data.get("imdbRating")
                    if imdb_rating and imdb_rating != "N/A":
                        try:
                            ratings_data["imdb_rating"] = float(imdb_rating)
                        except ValueError:
                            pass

                    # Update cache and save
                    self.cache[imdb_id] = ratings_data
                    self._save_cache()
                else:
                    print(f"[OMDb] API response error for {imdb_id}: {data.get('Error')}")
            else:
                print(f"[OMDb] HTTP Error for {imdb_id}: Status {response.status_code}")
        except Exception as e:
            print(f"[OMDb] Exception fetching ratings for {imdb_id}: {e}")

        return ratings_data
