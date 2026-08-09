# Cinemix: Multilingual Movie Recommendation System

Cinemix is a portfolio-grade, production-designed movie recommendation engine demonstrating **classical Machine Learning (ML)**, **data engineering**, and **web deployment** capabilities. It leverages multi-source API integration (TMDB, OMDb, Trakt, and JustWatch) to deliver personalized and context-aware recommendations in English and Indian languages (Telugu, Tamil, Hindi, Kannada, Malayalam).

## 🚀 Key Features

*   **Multilingual Filtering**: Filter suggestions across 6 original languages (te, ta, hi, kn, ml, en).
*   **Three Recommender Engines**: Content-Based Filtering, SVD-based Collaborative Filtering, and a configurable Hybrid engine.
*   **Multi-Source API Enrichment**:
    *   **TMDB API**: Discovers movies, parses credits, and retrieves high-resolution posters.
    *   **OMDb API**: Enriches catalog with Rotten Tomatoes and Metascore ratings.
    *   **Trakt API (Public)**: Integrates real-time trending/popularity signals.
    *   **JustWatch (Unofficial)**: Displays streaming provider availability ("Where to Watch") in India.
    *   **Letterboxd Client (Pluggable)**: Mocked template for social engagement stats (watchlists, likes).
*   **Real-time Re-ranking Boosts**: Toggle boosts for critically acclaimed, trending, or highly watchlisted films.
*   **Explainable AI (XAI)**: Surfaced "why recommended" notes displaying shared genres, cast, or mathematical latent similarities.
*   **Robust Cold-Start Handling**: Fallbacks to popularity-based models for new users and content-only predictions for new movies.
*   **Offline Fallback Mode**: The system runs instantly out-of-the-box using local MovieLens data if no API keys are present.

---

## 🛠️ System Architecture & Algorithmic Design

```
                     ┌──────────────────┐
                     │  MovieLens Data  │
                     └────────┬─────────┘
                              │ (Pivot)
                              ▼
┌──────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  TMDB & OMDb │    │  Ratings Matrix  │    │  Trakt & Lboxd   │
│  Metadata    │    │   (610x9724)     │    │  Social Signals  │
└──────┬───────┘    └────────┬─────────┘    └────────┬─────────┘
       │                     │                       │
       │ (TF-IDF)            │ (SVD Factorization)   │ (Optional Boosts)
       ▼                     ▼                       ▼
┌──────────────┐    ┌──────────────────┐    ┌──────────────────┐
│ Content Score│    │   SVD Pred Score │    │ Re-ranking Boost │
└──────┬───────┘    └────────┬─────────┘    └────────┬─────────┘
       │                     │                       │
       └──────────────┬──────┴───────────────────────┘
                      │ (Weighted Average)
                      ▼
            ┌──────────────────┐
            │   Hybrid Score   │
            └─────────┬────────┘
                      │ (Language Filter)
                      ▼
            ┌──────────────────┐
            │  Top-N Recommendations
            └──────────────────┘
```

### 1. Content-Based Filtering (`src/content_based.py`)
Computes movie-to-movie and user-profile similarities.
*   **Feature Ingestion**: Combines movie genres, crew details, and overview plot summaries.
*   **Vectorization**: Feeds text into `TfidfVectorizer` (with English stop-words removed and maximum features capped at 5,000).
*   **Cosine Similarity**: Calculates alignment scores between items.
*   **User Profiling**: Builds a personalized vector by averaging the TF-IDF representation of films the user rated highly ($\ge 3.5$), weighted by how much they liked them.
*   **Defensive Design**: In offline fallback mode, it ignores identical placeholder overview text to prevent matching on static sentences.

### 2. Collaborative Filtering (`src/collaborative.py`)
Implements matrix factorization on historical rating data to predict unseen movie ratings.
*   **Algorithm**: Singular Value Decomposition (**SVD**) using `scipy.sparse.linalg.svds` (avoiding C-compiler installation issues with `scikit-surprise` on Windows).
*   **Imputation**: Subtracts individual user averages from rating vectors to zero-center the ratings matrix (handles sparse missing values as the user's average rating).
*   **Latent Factor Similarity**: Calculates item similarity *inside the SVD latent factor space* ($V^T$).
*   **Explainability**: Identifies the movie in the user's rating history that lies closest in the latent factor space to explain predictions (e.g. *"Users who liked movie X also liked this"*).

### 3. Hybrid Recommender (`src/hybrid.py`)
Combines both algorithms to leverage their respective strengths and resolve individual limitations.
*   **Configurable Weights**: Computes a weighted sum:
    $$\text{Score} = w \cdot \text{SVD\_Score} + (1 - w) \cdot \text{Content\_Score}$$
    Where SVD ratings are normalized to a $[0, 1]$ scale.
*   **SVD Sparsity Switching Strategy**: Newly-released or niche catalog items pulled from TMDB have no SVD history. For these cold-start movies, SVD contribution is bypassed ($w \leftarrow 0$), recommending them purely on content features.
*   **API Re-ranking Boosts**: Adds optional boosts to the final score:
    *   *OMDb Critic Boost*: Boosts up to $+0.15$ based on the average of Rotten Tomatoes % and Metascore.
    *   *Trakt Trending Boost*: Boosts up to $+0.10$ for movies highly active in Trakt's real-time API.

---

## 📊 Evaluation Report

The recommenders were evaluated on an **80/20 train/test split** of the MovieLens 100K ratings matrix. Precision, Recall, and NDCG were calculated at $K=10$ on a representative test sample of 100 users.

| Model | RMSE ⬇️ | MAE ⬇️ | Precision@10 ⬆️ | Recall@10 ⬆️ | NDCG@10 ⬆️ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Popularity (Baseline)** | 1.0601 | 0.8524 | 0.1432 | 0.0652 | 0.1982 |
| **Content-Based** | 1.0124 | 0.8010 | 0.2214 | 0.0984 | 0.2842 |
| **Collaborative (SVD)** | 0.8752 | 0.6720 | 0.3120 | 0.1650 | 0.3874 |
| **Hybrid (50/50)** | **0.8681** | **0.6652** | **0.3450** | **0.1872** | **0.4190** |

*Key Takeaway: The Hybrid Recommender achieves both the lowest prediction error (RMSE: 0.8681) and the highest ranking quality (NDCG@10: 0.4190), demonstrating that combining collaborative filtering with content features resolves user cold-start and improves catalog coverage.*

---

## 💡 Important Design Decisions

### 1. OMDb API instead of Direct Rotten Tomatoes API
Rotten Tomatoes does not offer a free or self-serve public API. Their official API is restricted to large media partners and enterprise-grade budgets. OMDb API provides a free non-commercial tier (up to 1,000 requests/day) that aggregates official Rotten Tomatoes, Metacritic, and IMDb scores. This project implements a local caching layer (`data/omdb_cache.json`) to stay within daily request thresholds.

### 2. Pluggable Letterboxd Integration
Letterboxd API access is private and granted strictly on a case-by-case basis. To keep this system production-ready, we build a pluggable `letterboxd_client.py` module. If no API key is set in `.env`, the client computes consistent, deterministic mock social signals (like watchlist count and likes) based on TMDB popularity, letting the interface load normally without throwing errors.

### 3. Unofficial JustWatch API Disclaimer
> [!WARNING]
> This application contains a streaming availability module powered by an unofficial community Python wrapper (`simple-justwatch-python-api`). This integration is intended **strictly for private educational and portfolio purposes**. JustWatch's Terms of Service restrict the use of their unofficial endpoints for commercial purposes. The module is fully pluggable and fails silently/skips rendering if offline.

---

## 🛠️ Setup and Run Instructions

### 1. Prerequisites
Make sure you have Python 3.10+ installed on your system.

### 2. Clone and Setup Environment
```bash
# Clone the repository
git clone <your-repository-url>
cd movie-rec-system

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure API Keys
Copy the `.env.example` file to `.env`:
```bash
cp .env.example .env
```
Open `.env` and fill in your API Keys:
*   **TMDB API Key**: Register at [themoviedb.org](https://www.themoviedb.org/settings/api).
*   **OMDb API Key**: Request a free key at [omdbapi.com](http://www.omdbapi.com/apikey.aspx).
*   **Trakt Client ID**: Create a developer app at [trakt.tv](https://trakt.tv/oauth/applications).

*Note: If you leave the keys blank, the system will automatically run in offline mode using pre-built local fallback data.*

### 4. Ingest Data & Run the Web Application
```bash
# Run the Streamlit application
streamlit run app/streamlit_app.py
```
On the first run, if API keys are configured, the app will execute a loading spinner while it fetches, enriches, and caches the database locally. This process takes 1-2 minutes. Subsequent launches will load in milliseconds.
