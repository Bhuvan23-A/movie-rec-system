import os
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class TMDBClient:
    """
    Client for interacting with The Movie Database (TMDB) API.
    Handles discovery of popular regional Indian/English movies and fetches detailed metadata.
    """
    def __init__(self):
        self.api_key = os.getenv("TMDB_API_KEY")
        self.base_url = "https://api.themoviedb.org/3"
        self.headers = {
            "accept": "application/json"
        }

    def is_configured(self) -> bool:
        """Checks if the API key is configured."""
        return bool(self.api_key)

    def discover_movies(self, language: str, region: str = "IN", pages: int = 3) -> list:
        """
        Discovers popular movies filtered by language and region.
        """
        if not self.is_configured():
            print("[TMDB] Warning: API Key not found. Cannot run discovery.")
            return []

        movies = []
        url = f"{self.base_url}/discover/movie"
        
        for page in range(1, pages + 1):
            params = {
                "api_key": self.api_key,
                "region": region,
                "with_original_language": language,
                "sort_by": "popularity.desc",
                "page": page,
                "vote_count.gte": 5  # Filter out very obscure movies
            }
            try:
                response = requests.get(url, params=params, headers=self.headers, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    movies.extend(data.get("results", []))
                else:
                    print(f"[TMDB] Error discovering page {page} for language '{language}': Status {response.status_code}")
                    break
            except Exception as e:
                print(f"[TMDB] Exception during discovery for language '{language}': {e}")
                break
                
        return movies

    def get_movie_details(self, tmdb_id: int) -> dict:
        """
        Retrieves detailed metadata for a movie, appending cast credit details in a single call.
        """
        if not self.is_configured():
            return {}

        url = f"{self.base_url}/movie/{tmdb_id}"
        params = {
            "api_key": self.api_key,
            "append_to_response": "credits"
        }
        try:
            response = requests.get(url, params=params, headers=self.headers, timeout=10)
            if response.status_code == 200:
                return response.json()
            else:
                print(f"[TMDB] Error fetching movie details for ID {tmdb_id}: Status {response.status_code}")
                return {}
        except Exception as e:
            print(f"[TMDB] Exception fetching movie details for ID {tmdb_id}: {e}")
            return {}

    def fetch_full_catalog(self, languages=["te", "ta", "hi", "kn", "ml", "en"], region="IN", pages_per_lang=3) -> list:
        """
        Builds a comprehensive movie catalog by discovering movies for multiple languages and
        enriching them with cast and IMDb IDs.
        """
        if not self.is_configured():
            print("[TMDB] API Key is missing. Cannot build catalog.")
            return []

        all_movie_details = []
        seen_ids = set()

        for lang in languages:
            print(f"[TMDB] Discovering movies for language: {lang} in region: {region}...")
            discovered_movies = self.discover_movies(language=lang, region=region, pages=pages_per_lang)
            print(f"[TMDB] Discovered {len(discovered_movies)} movies for language: {lang}")

            for movie in discovered_movies:
                tmdb_id = movie.get("id")
                if tmdb_id in seen_ids:
                    continue
                seen_ids.add(tmdb_id)

                # Fetch detailed metadata (genres, cast, IMDb ID)
                details = self.get_movie_details(tmdb_id)
                if details:
                    # Extract fields cleanly
                    genres = [g.get("name") for g in details.get("genres", [])]
                    
                    # Extract top 5 cast members
                    credits = details.get("credits", {})
                    cast_list = [member.get("name") for member in credits.get("cast", [])[:5]]
                    
                    movie_record = {
                        "tmdb_id": tmdb_id,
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
                    }
                    all_movie_details.append(movie_record)

        print(f"[TMDB] Enriched and loaded {len(all_movie_details)} unique movies.")
        return all_movie_details

    def get_trending_movies(self, time_window: str = "day") -> list:
        """
        Fetches currently trending movies on TMDB.
        """
        if not self.is_configured():
            return []
        url = f"{self.base_url}/trending/movie/{time_window}"
        params = {"api_key": self.api_key}
        try:
            response = requests.get(url, params=params, headers=self.headers, timeout=10)
            if response.status_code == 200:
                return response.json().get("results", [])
            else:
                print(f"[TMDB] Error fetching trending movies: Status {response.status_code}")
                return []
        except Exception as e:
            print(f"[TMDB] Exception fetching trending movies: {e}")
            return []

    def get_popular_movies(self, page: int = 1) -> list:
        """
        Fetches popular movies on TMDB.
        """
        if not self.is_configured():
            return []
        url = f"{self.base_url}/movie/popular"
        params = {"api_key": self.api_key, "page": page}
        try:
            response = requests.get(url, params=params, headers=self.headers, timeout=10)
            if response.status_code == 200:
                return response.json().get("results", [])
            else:
                print(f"[TMDB] Error fetching popular movies: Status {response.status_code}")
                return []
        except Exception as e:
            print(f"[TMDB] Exception fetching popular movies: {e}")
            return []

    def get_popularity_signals(self) -> dict:
        """
        Retrieves trending and popular movies from TMDB to create a unified popularity mapping.
        Maps TMDB Movie ID -> popularity metrics.
        """
        signals = {}
        
        # 1. Fetch trending movies (day)
        trending = self.get_trending_movies(time_window="day")
        for idx, movie in enumerate(trending):
            tmdb_id = movie.get("id")
            if tmdb_id:
                signals[tmdb_id] = {
                    "is_trending": True,
                    "trending_rank": idx + 1,
                    "popularity_score": 1.0 - (idx / max(len(trending), 1))  # [0, 1] normalized score
                }

        # 2. Fetch popular movies
        popular = self.get_popular_movies(page=1)
        for idx, movie in enumerate(popular):
            tmdb_id = movie.get("id")
            if tmdb_id:
                if tmdb_id in signals:
                    signals[tmdb_id]["is_popular"] = True
                    signals[tmdb_id]["popularity_score"] += 0.5  # Boost popular + trending
                else:
                    signals[tmdb_id] = {
                        "is_trending": False,
                        "is_popular": True,
                        "popularity_score": 0.5 - (idx / max(2 * len(popular), 1))  # [0, 0.5] score
                    }
                    
        return signals

