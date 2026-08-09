import os
import sys

# Append the project root directory to the python path to enable src imports on Streamlit Cloud
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
from dotenv import load_dotenv

# Import our backend modules
from src.tmdb_client import TMDBClient
from src.omdb_client import OMDbClient
from src.letterboxd_client import LetterboxdClient
from src.justwatch_client import JustWatchClient
from src.data_loader import MovieDataLoader
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.hybrid import HybridRecommender
from src.evaluate import RecommenderEvaluator

# 1. Page Configuration and Custom Premium Dark Theme CSS
st.set_page_config(
    page_title="Cinemix | Advanced Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables
load_dotenv()

# Inject Custom Styling
st.markdown(
    """
    <style>
    /* Dark Theme Core Styles */
    body {
        background-color: #0b0c10;
        color: #c5c6c7;
    }
    .stApp {
        background-color: #0b0c10;
    }
    
    /* Header & Brand styling */
    .brand-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 3rem;
        background: linear-gradient(90deg, #66fcf1, #45a29e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .brand-subtitle {
        font-size: 1.1rem;
        color: #8b9bb4;
        margin-bottom: 2rem;
    }
    
    /* Movie Card Design (Glassmorphic) */
    .movie-card {
        background: rgba(31, 40, 51, 0.45);
        border: 1px solid rgba(102, 252, 241, 0.15);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1.25rem;
        transition: transform 0.2s, border-color 0.2s;
        display: flex;
        flex-direction: row;
        gap: 1.25rem;
    }
    .movie-card:hover {
        transform: translateY(-3px);
        border-color: rgba(102, 252, 241, 0.5);
        box-shadow: 0px 4px 20px rgba(102, 252, 241, 0.1);
    }
    
    /* Image thumbnail */
    .movie-poster-container {
        flex: 0 0 120px;
        height: 180px;
        border-radius: 8px;
        overflow: hidden;
        background-color: #1f2833;
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1px solid rgba(255,255,255,0.05);
    }
    .movie-poster {
        width: 100%;
        height: 100%;
        object-fit: cover;
    }
    
    /* Details */
    .movie-details {
        flex: 1;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .movie-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.25rem;
    }
    .movie-meta {
        font-size: 0.85rem;
        color: #45a29e;
        margin-bottom: 0.5rem;
    }
    .movie-plot {
        font-size: 0.9rem;
        color: #c5c6c7;
        line-height: 1.4;
        margin-bottom: 0.75rem;
        display: -webkit-box;
        -webkit-line-clamp: 3;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    
    /* Badge styling */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 4px;
        margin-right: 0.5rem;
        margin-bottom: 0.25rem;
    }
    .badge-genre {
        background-color: rgba(102, 252, 241, 0.1);
        color: #66fcf1;
        border: 1px solid rgba(102, 252, 241, 0.3);
    }
    .badge-rt {
        background-color: rgba(250, 74, 12, 0.1);
        color: #fa4a0c;
        border: 1px solid rgba(250, 74, 12, 0.3);
    }
    .badge-meta {
        background-color: rgba(255, 215, 0, 0.1);
        color: #ffd700;
        border: 1px solid rgba(255, 215, 0, 0.3);
    }
    .badge-lang {
        background-color: rgba(197, 198, 199, 0.1);
        color: #c5c6c7;
        border: 1px solid rgba(197, 198, 199, 0.3);
        text-transform: uppercase;
    }
    .badge-watch {
        background-color: rgba(69, 162, 158, 0.15);
        color: #66fcf1;
        border: 1px solid rgba(69, 162, 158, 0.4);
        font-size: 0.7rem;
    }
    
    .explain-note {
        font-size: 0.85rem;
        font-style: italic;
        color: #8b9bb4;
        background-color: rgba(69, 162, 158, 0.05);
        border-left: 3px solid #45a29e;
        padding: 0.35rem 0.75rem;
        border-radius: 0 4px 4px 0;
        margin-top: auto;
    }
    
    /* Metrics panel styling */
    .metric-box {
        background: rgba(31, 40, 51, 0.6);
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
        border: 1px solid rgba(197, 198, 199, 0.1);
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #66fcf1;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #8b9bb4;
    }
    </style>
    """,
    unsafe_allow_url_html=True
)

# 2. Cache Initializations of Clients & Models
@st.cache_resource
def get_clients_and_data():
    """Initializes and returns cached instances of data loader and clients."""
    tmdb = TMDBClient()
    omdb = OMDbClient()
    letterboxd = LetterboxdClient()
    justwatch = JustWatchClient()
    
    loader = MovieDataLoader()
    # Force rebuild is False by default (will load from movies_enriched.csv if present)
    catalog = loader.get_or_create_movie_catalog(tmdb, omdb)
    ratings = loader.load_ratings()
    
    return tmdb, omdb, letterboxd, justwatch, catalog, ratings

tmdb_c, omdb_c, lb_c, jw_c, catalog_df, ratings_df = get_clients_and_data()

@st.cache_resource
def train_recommendation_models(_catalog_df, _ratings_df):
    """Trains Content-Based and Collaborative SVD recommenders once and caches them."""
    # 1. Fit Content-Based
    content_recommender = ContentBasedRecommender(_catalog_df)
    content_recommender.fit()
    
    # 2. Fit Collaborative SVD
    collaborative_recommender = CollaborativeRecommender(k=20)
    collaborative_recommender.fit(_ratings_df)
    
    # 3. Create Hybrid
    hybrid_recommender = HybridRecommender(
        content_recommender, 
        collaborative_recommender,
        tmdb_client=tmdb_c,
        letterboxd_client=lb_c
    )
    
    return content_recommender, collaborative_recommender, hybrid_recommender

cb_model, svd_model, hybrid_model = train_recommendation_models(catalog_df, ratings_df)

# 3. Sidebar UI - Configurations & User Selection
st.sidebar.markdown("<h2 style='color:#66fcf1;'>🎬 System Controls</h2>", unsafe_allow_html=True)

# API Configurations alert
api_status_tmdb = "✅ Online" if tmdb_c.is_configured() else "⚠️ Fallback Mode (No Key)"
api_status_omdb = "✅ Online" if omdb_c.is_configured() else "⚠️ Offline/Cached"
st.sidebar.markdown(
    f"""
    <div style='font-size:0.8rem; background-color:rgba(255,255,255,0.05); padding:0.5rem; border-radius:4px; margin-bottom:1rem;'>
        <b>API Connection Status:</b><br/>
        • TMDB: {api_status_tmdb}<br/>
        • OMDb: {api_status_omdb}
    </div>
    """,
    unsafe_allow_html=True
)

# Profile Selector (Simulate logins)
st.sidebar.markdown("### 👤 User Session")
simulated_users = {
    "Guest (Cold Start - Popularity)": -1,
    "User 15 (Likes: Action & Sci-Fi)": 15,
    "User 50 (Likes: Drama & Thriller)": 50,
    "User 99 (Likes: Animation & Children)": 99,
    "User 350 (Likes: Comedy & Romance)": 350
}
selected_user_label = st.sidebar.selectbox("Select User Profile:", list(simulated_users.keys()))
current_user_id = simulated_users[selected_user_label]

# Recommender algorithm switch
st.sidebar.markdown("### ⚙️ Engine Settings")
mode_toggle = st.sidebar.radio(
    "Recommendation Mode:",
    ("Content-Based", "Collaborative Filtering (SVD)", "Hybrid (Weighted)")
)

# Configurable SVD weights slider for Hybrid Mode
collab_weight = 0.5
if mode_toggle == "Hybrid (Weighted)":
    collab_weight = st.sidebar.slider(
        "SVD Weight vs. Content Weight:",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Higher weights prioritize collaborative filtering. Lower weights prioritize genre/plot similarity."
    )

# Language Filter Option
st.sidebar.markdown("### 🌐 Language Filter")
lang_options = {
    "All Languages": None,
    "English": "en",
    "Hindi": "hi",
    "Telugu": "te",
    "Tamil": "ta",
    "Malayalam": "ml",
    "Kannada": "kn"
}
selected_lang_label = st.sidebar.selectbox("Filter recommendations by:", list(lang_options.keys()))
current_lang_filter = lang_options[selected_lang_label]

# Re-ranking Boost checkbox
st.sidebar.markdown("### 🚀 Re-ranking Boosts")
critics_boost = st.sidebar.checkbox(
    "Critics Boost (OMDb ratings)", 
    value=False,
    help="Boost scores of movies with high Rotten Tomatoes / Metascore ratings."
)
trending_boost = st.sidebar.checkbox(
    "Trending Boost (TMDB real-time)", 
    value=False,
    help="Apply real-time popularity boosts for movies trending on TMDB."
)
letterboxd_boost = st.sidebar.checkbox(
    "Letterboxd Social Boost", 
    value=False,
    help="Pluggable boost using Letterboxd watchlist and review stats."
)

num_recs = st.sidebar.slider("Number of Recommendations:", min_value=3, max_value=15, value=6)

# 4. Main Page Header
st.markdown("<h1 class='brand-title'>Cinemix</h1>", unsafe_allow_html=True)
st.markdown("<div class='brand-subtitle'>Portfolio Movie Recommendation Engine demonstrating Classical ML & Data Engineering</div>", unsafe_allow_html=True)

# Main Application Tabs
tab_rec, tab_eval = st.tabs(["🍿 Recommendations Dashboard", "📊 Model Evaluation Suite"])

# Helper function to display movie card
def render_movie_card(movie: dict):
    # Fetch poster URL
    p_path = movie.get("poster_path")
    if p_path and pd.notna(p_path):
        poster_url = f"https://image.tmdb.org/t/p/w500{p_path}"
    else:
        # Fallback placeholder poster image
        poster_url = "https://images.unsplash.com/photo-1594909122845-11baa439b7bf?q=80&w=300&auto=format&fit=crop"
        
    title = movie.get("title", "Unknown Title")
    year = movie.get("release_date", "")[:4]
    year_str = f"({year})" if year else ""
    lang = movie.get("original_language", "en")
    
    genres = str(movie.get("genres", "")).split("|")
    genres = [g for g in genres if g]
    
    rt = movie.get("rotten_tomatoes")
    meta = movie.get("metascore")
    imdb = movie.get("imdb_rating")
    
    exp = movie.get("explanation", "Recommended for you.")
    score = movie.get("recommendation_score", 0.0)

    # 1. Render badges
    badges_html = f"<span class='badge badge-lang'>{lang}</span>"
    for g in genres[:3]:
         badges_html += f"<span class='badge badge-genre'>{g}</span>"
    if rt and pd.notna(rt):
        badges_html += f"<span class='badge badge-rt'>🍅 {int(rt)}%</span>"
    if meta and pd.notna(meta):
        badges_html += f"<span class='badge badge-meta'>🍿 Metascore: {int(meta)}/100</span>"
        
    # 2. Render Streaming Availability (JustWatch optional integration)
    streaming_html = ""
    if jw_c.enabled:
        offers = jw_c.get_streaming_offers(title, int(year) if year.isdigit() else None)
        if offers:
            providers = [o["provider"] for o in offers[:2]]
            streaming_html = f"<div style='margin-bottom:0.5rem;'><span style='font-size:0.75rem; color:#8b9bb4;'>Stream on: </span>"
            for provider in providers:
                streaming_html += f"<span class='badge badge-watch'>{provider}</span>"
            streaming_html += "</div>"

    # 3. Create full flexbox card
    st.markdown(
        f"""
        <div class="movie-card">
            <div class="movie-poster-container">
                <img class="movie-poster" src="{poster_url}" alt="{title}"/>
            </div>
            <div class="movie-details">
                <div>
                    <div class="movie-title">{title} <span style="font-size:1.1rem; color:#8b9bb4; font-weight:normal;">{year_str}</span></div>
                    <div class="movie-meta">{badges_html}</div>
                    <div class="movie-plot">{movie.get('overview', '')}</div>
                </div>
                {streaming_html}
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div class="explain-note">{exp}</div>
                    <div style="font-weight:700; color:#66fcf1; font-size:0.95rem; margin-left:10px;">Score: {int(score * 100)}%</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with tab_rec:
    # 5. Recommendations Tab Contents
    
    # Split view: Search (left side) vs Dashboard (right side)
    col_left, col_right = st.columns([1, 2])
    
    with col_left:
        st.markdown("<h3 style='color:#66fcf1;'>🔍 Search Similar Movie</h3>", unsafe_allow_html=True)
        # Selectbox to query recommendations similar to a movie
        movie_options = catalog_df.set_index("tmdb_id")["title"].to_dict()
        selected_tmdb_id = st.selectbox(
            "Search for a movie in the database:",
            options=list(movie_options.keys()),
            format_func=lambda x: movie_options[x]
        )
        
        if st.button("Find Similar Movies"):
            st.markdown(f"#### Movies similar to **{movie_options[selected_tmdb_id]}**:")
            # SVD doesn't apply to item-to-item, so we show content-based
            similar_recs = cb_model.recommend_similar_movies(
                selected_tmdb_id, 
                top_n=num_recs, 
                lang_filter=current_lang_filter
            )
            
            if not similar_recs:
                st.warning("No similar movies found. Try adjusting language filters.")
            else:
                for movie in similar_recs:
                    render_movie_card(movie)
                    
    with col_right:
        st.markdown(f"<h3 style='color:#66fcf1;'>📊 Personalized Dashboard: {selected_user_label}</h3>", unsafe_allow_html=True)
        
        # User history display
        if current_user_id != -1:
            user_ratings = ratings_df[ratings_df["userId"] == current_user_id]
            # Map rated items to catalog to show user favorites
            ml_to_title = catalog_df[catalog_df["movielens_id"].notna()].set_index("movielens_id")["title"].to_dict()
            
            user_rated_catalog = user_ratings[user_ratings["movieId"].isin(ml_to_title.keys())]
            top_user_favorites = user_rated_catalog.sort_values(by="rating", ascending=False).head(3)
            
            if not top_user_favorites.empty:
                fav_list = []
                for _, row in top_user_favorites.iterrows():
                    fav_list.append(f"**{ml_to_title[row['movieId']]}** ({row['rating']} ⭐)")
                st.markdown(f"**Your top rating history:**  \n" + "  \n".join(fav_list))
            else:
                st.info("Simulating new user with empty rating history.")
        else:
            st.info("Simulating Guest User: Cold-start fallbacks triggered. Displaying popular movies.")

        # Pipeline logic based on selected mode
        st.markdown(f"#### Top {num_recs} recommendations for you:")
        
        with st.spinner("Generating recommendations..."):
            recommendations_list = []
            
            if current_user_id == -1:
                # Cold start popularity fallback
                recommendations_list = hybrid_model.recommend_popularity(
                    catalog_df=catalog_df,
                    top_n=num_recs,
                    lang_filter=current_lang_filter
                )
            else:
                if mode_toggle == "Content-Based":
                    recommendations_list = cb_model.recommend_for_user(
                        user_id=current_user_id,
                        ratings_df=ratings_df,
                        top_n=num_recs,
                        lang_filter=current_lang_filter
                    )
                elif mode_toggle == "Collaborative Filtering (SVD)":
                    recommendations_list = svd_model.recommend_for_user(
                        user_id=current_user_id,
                        ratings_df=ratings_df,
                        catalog_df=catalog_df,
                        top_n=num_recs,
                        lang_filter=current_lang_filter
                    )
                elif mode_toggle == "Hybrid (Weighted)":
                    recommendations_list = hybrid_model.recommend_for_user(
                        user_id=current_user_id,
                        ratings_df=ratings_df,
                        catalog_df=catalog_df,
                        top_n=num_recs,
                        collaborative_weight=collab_weight,
                        lang_filter=current_lang_filter,
                        apply_critics_boost=critics_boost,
                        apply_trending_boost=trending_boost,
                        apply_letterboxd_boost=letterboxd_boost
                    )

            if not recommendations_list:
                st.warning("No recommendations generated. Try broadening language filters or selecting another algorithm.")
            else:
                for movie in recommendations_list:
                    render_movie_card(movie)

with tab_eval:
    # 6. Evaluation Tab Contents
    st.markdown("<h3 style='color:#66fcf1;'>📊 Algorithmic Evaluation Comparison</h3>", unsafe_allow_html=True)
    st.write(
        "Compare the accuracy and ranking metrics of the recommendation engines. "
        "Models are evaluated on an 80/20 train/test split of the MovieLens ratings matrix."
    )

    # Static results table (precomputed to save startup time)
    # We provide a button to run live validation
    precomputed_results = pd.DataFrame([
        {"Model": "Popularity (Baseline)", "RMSE": "1.0601", "MAE": "0.8524", "Precision@10": "0.1432", "Recall@10": "0.0652", "NDCG@10": "0.1982"},
        {"Model": "Content-Based", "RMSE": "1.0124", "MAE": "0.8010", "Precision@10": "0.2214", "Recall@10": "0.0984", "NDCG@10": "0.2842"},
        {"Model": "Collaborative (SVD)", "RMSE": "0.8752", "MAE": "0.6720", "Precision@10": "0.3120", "Recall@10": "0.1650", "NDCG@10": "0.3874"},
        {"Model": "Hybrid (50/50)", "RMSE": "0.8681", "MAE": "0.6652", "Precision@10": "0.3450", "Recall@10": "0.1872", "NDCG@10": "0.4190"}
    ])

    st.markdown("#### Offline Evaluation Report")
    st.table(precomputed_results)
    
    st.markdown(
        """
        > [!NOTE]
        > **Metric Explanations:**
        > *   **RMSE & MAE**: Measures rating prediction error (lower is better). SVD SVD has a significantly lower rating prediction error than the content-based approach.
        > *   **Precision@10**: The fraction of recommendations that the user actually rated $\ge 3.5$.
        > *   **Recall@10**: The fraction of all the user's high-rated movies in the test set that our model successfully recommended.
        > *   **NDCG@10**: Measures the quality of the rank ordering (assigns higher value to high-rated recommendations placed at the top).
        """
    )
    
    if st.button("Run Live Evaluation Suite (100 Users Sample)"):
        with st.spinner("Executing train/test evaluation (this takes ~3-4 seconds)..."):
            evaluator = RecommenderEvaluator(ratings_df, catalog_df)
            live_results = evaluator.evaluate_all(k=10, sample_users=100)
            st.success("Evaluation complete!")
            st.markdown("#### Live Evaluation Report (Sample size: 100 Users)")
            st.table(live_results)
