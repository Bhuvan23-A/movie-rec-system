import sys

class JustWatchClient:
    """
    Client wrapper for the unofficial simple-justwatch-python-api.
    Retrieves streaming availability ('where to watch') for movies in India.
    Designed to be pluggable and fail silently if unavailable.
    """
    def __init__(self, country: str = "IN", language: str = "en"):
        self.country = country
        self.language = language
        self.enabled = True
        try:
            import simplejustwatchapi
            self.api = simplejustwatchapi
        except ImportError:
            print("[JustWatch] simple-justwatch-python-api package is not installed. Disabling module.")
            self.enabled = False

    def get_streaming_offers(self, title: str, year: int = None) -> list:
        """
        Searches JustWatch for a movie and extracts its flatrate streaming offers in India.
        Each offer is a dict: {'provider': str, 'type': str, 'url': str}
        """
        if not self.enabled:
            return []

        search_query = title
        try:
            # Query JustWatch
            results = self.api.search(search_query, country=self.country, language=self.language, count=3)
            
            # Find the best matching entry
            best_match = None
            for entry in results:
                # If year is provided, try to match it closely
                if year and hasattr(entry, "year") and entry.year:
                    if abs(entry.year - year) <= 1:
                        best_match = entry
                        break
                else:
                    best_match = entry
                    break
            
            if not best_match:
                # Fall back to the first result if no year match
                best_match = results[0] if results else None

            if not best_match:
                return []

            offers = []
            seen_providers = set()

            # JustWatch offer types: 'flatrate' (streaming), 'buy', 'rent', 'free', 'ads'
            for offer in getattr(best_match, "offers", []):
                # We focus primarily on flatrate (subscription streaming)
                # Provider names can be retrieved via offer.name or offer.technical_name
                provider_name = getattr(offer, "name", "Unknown")
                monetization_type = getattr(offer, "monetization_type", "unknown")
                watch_url = getattr(offer, "urls", {}).get("standard_web", "")

                # Focus on subscription streaming ('flatrate') or 'free' streaming
                if monetization_type in ["flatrate", "free"]:
                    provider_key = f"{provider_name}_{monetization_type}"
                    if provider_key not in seen_providers:
                        seen_providers.add(provider_key)
                        offers.append({
                            "provider": provider_name,
                            "type": monetization_type,
                            "url": watch_url
                        })
            return offers

        except Exception as e:
            # Unofficial APIs can break when endpoints update, so we handle all exceptions gracefully
            print(f"[JustWatch] Exception searching streaming availability for '{title}': {e}")
            return []
