import streamlit as st
import pickle
import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
from hybrid_recommender import HybridRecommender

# ------------------------------
# Page Configuration
# ------------------------------
st.set_page_config(
    page_title="Movie Magic Recommender",
    page_icon="🍿",
    layout="wide"
)
 
# ------------------------------
# Session State Initialization
# ------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = None
if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "history" not in st.session_state:
    st.session_state.history = []  # Stores movie_id of recently viewed movies
if "mode" not in st.session_state:
    st.session_state.mode = None
if "selected_movie" not in st.session_state:
    st.session_state.selected_movie = None
if "random_movie" not in st.session_state:
    st.session_state.random_movie = None


# ------------------------------
# TMDB API and Helper Functions
# ------------------------------
TMDB_API_KEY = st.secrets["tmdb"]["api_key"]

def requests_retry_session(
    retries=5,
    backoff_factor=1,
    status_forcelist=(500, 502, 504),
    session=None,
):
    session = session or requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session

def fetch_poster(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}"
        headers = {"Authorization": f"Bearer {TMDB_API_KEY}", "accept": "application/json"}
        response = requests_retry_session().get(url, headers=headers)
        if response.status_code == 200:
            data = response.json()
            poster_path = data.get("poster_path")
            if poster_path:
                return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except Exception as e:
        print(e)
    return None

def fetch_trailer(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}/videos"
        headers = {"Authorization": f"Bearer {TMDB_API_KEY}", "accept": "application/json"}
        response = requests_retry_session().get(url, headers=headers)
        if response.status_code == 200:
            for video in response.json().get("results", []):
                if video.get("type") == "Trailer" and video.get("site") == "YouTube":
                    return f"https://youtu.be/{video['key']}"
    except Exception as e:
        print(e)
    return None

def get_movie_details(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?append_to_response=credits,videos"
        headers = {"Authorization": f"Bearer {TMDB_API_KEY}", "accept": "application/json"}
        response = requests_retry_session().get(url, headers=headers)
        if response.status_code == 200:
            data = response.json()
            # Directors
            directors = [
                crew["name"]
                for crew in data.get("credits", {}).get("crew", [])
                if crew.get("job") == "Director"
            ]
            # Cast (top 5)
            cast = data.get("credits", {}).get("cast", [])[:5]
            cast_details = []
            for actor in cast:
                cast_details.append({
                    "name": actor.get("name"),
                    "character": actor.get("character"),
                    "profile": f"https://image.tmdb.org/t/p/w500{actor['profile_path']}" if actor.get("profile_path") else None
                })
            genres = ", ".join([g["name"] for g in data.get("genres", [])]) if data.get("genres") else "N/A"
            budget = f"${data.get('budget', 0):,}" if data.get("budget", 0) > 0 else "N/A"
            revenue = f"${data.get('revenue', 0):,}" if data.get("revenue", 0) > 0 else "N/A"
            available_in = ", ".join([lang["english_name"] for lang in data.get("spoken_languages", [])]) if data.get("spoken_languages") else "N/A"
            return {
                "rating": data.get("vote_average"),
                "vote_count": data.get("vote_count"),
                "release_date": data.get("release_date"),
                "runtime": data.get("runtime"),
                "tagline": data.get("tagline"),
                "overview": data.get("overview"),
                "director": ", ".join(directors) if directors else "N/A",
                "cast": cast_details,
                "genres": genres,
                "budget": budget,
                "revenue": revenue,
                "available_in": available_in,
            }
    except Exception as e:
        print(e)
    return None

def recommend(movie):
    index = movies[movies["title"] == movie].index[0]
    distances = sorted(list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1])
    recommendations = []
    # Take the next 5 most similar movies
    for i in distances[1:6]:
        rec_movie_id = movies.iloc[i[0]].movie_id
        poster = fetch_poster(rec_movie_id)
        if poster:
            recommendations.append({
                "title": movies.iloc[i[0]].title,
                "poster": poster,
                "trailer": fetch_trailer(rec_movie_id)
            })
    return recommendations

def get_random_movie():
    random_movie = movies.sample(1).iloc[0]
    return {
        "title": random_movie["title"],
        "poster": fetch_poster(random_movie["movie_id"]),
        "trailer": fetch_trailer(random_movie["movie_id"]),
        "movie_id": random_movie["movie_id"]
    }

def update_history(movie_id):
    # Add the movie to recently viewed if it's not the same as the last viewed
    if not st.session_state.history or st.session_state.history[-1] != movie_id:
        st.session_state.history.append(movie_id)
        if len(st.session_state.history) > 5:
            st.session_state.history.pop(0)

@st.cache_data(ttl=3600)  # Cache for 1 hour
def get_trending_movies(time_window="week"):
    try:
        url = f"https://api.themoviedb.org/3/trending/movie/{time_window}"
        headers = {"Authorization": f"Bearer {TMDB_API_KEY}", "accept": "application/json"}
        response = requests_retry_session().get(url, headers=headers)
        if response.status_code == 200:
            data = response.json()
            trending = data.get("results", [])
            trending_list = []
            for movie in trending:
                trending_list.append({
                    "title": movie.get("title"),
                    "poster": f"https://image.tmdb.org/t/p/w500{movie.get('poster_path')}" if movie.get("poster_path") else None,
                    "movie_id": movie.get("id")
                })
            return trending_list
        else:
            return []
    except Exception as e:
        print(e)
        return []

# ------------------------------
# Load Data
# ------------------------------
movies = pickle.load(open("model_files/movie_list.pkl", "rb"))
similarity = pickle.load(open("model_files/similarity.pkl", "rb"))

# Initialize Hybrid Recommender (Lazily or on startup)
@st.cache_resource
def get_hybrid_engine():
    return HybridRecommender()

hybrid_engine = get_hybrid_engine()

# ------------------------------
# View Controllers
# ------------------------------

def login_page():
    st.markdown("""
        <div style='text-align: center; margin-top: 5rem;'>
            <h1 style='color: #FF4B4B;'>🎬 SmartFlix</h1>
            <p style='font-size: 1.2rem; margin-bottom: 2rem;'>
                Your Personal AI Movie Butler
            </p>
        </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("### 🔐 Login / Register")
        username = st.text_input("Enter your username", placeholder="e.g. johndoe")
        if st.button("Access Dashboard", use_container_width=True):
            if username:
                user_id = hybrid_engine.get_or_create_user(username)
                st.session_state.logged_in = True
                st.session_state.username = username
                st.session_state.user_id = user_id
                st.rerun()
            else:
                st.warning("Please enter a username.")
        
        st.info("💡 Note: If the username doesn't exist, a new account will be created automatically.")

def dashboard_page():
    # Header
    st.markdown(f"""
        <h1 style='text-align: center; color: #FF4B4B; margin-bottom: 0.5em;'>
            Welcome back, {st.session_state.username}! 👋
        </h1>
    """, unsafe_allow_html=True)
    
    # ------------------------------
    # Sidebar: User Profile, Logout & Ratings
    # ------------------------------
    with st.sidebar:
        st.header("👤 User Profile")
        st.write(f"**Username:** {st.session_state.username}")
        st.write(f"**User ID:** {st.session_state.user_id}")
        
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.username = None
            st.session_state.user_id = None
            st.rerun()

        st.markdown("---")
        
        st.subheader("⭐ Rate a Movie")
        rate_movie_name = st.selectbox("Select movie to rate:", movies['title'].values, key="rate_movie_select")
        rating_val = st.slider("Your Rating", 1, 5, 3)
        
        if st.button("Submit Rating"):
            success, msg = hybrid_engine.add_user_rating(st.session_state.user_id, rate_movie_name, rating_val)
            if success:
                st.success(msg)
            else:
                st.error(msg)
        
        st.markdown("---")
        st.subheader("📜 Recent Ratings")
        rated_movies = hybrid_engine.get_user_rated_movies(st.session_state.user_id)
        if rated_movies:
            for item in rated_movies[-5:]: # Show last 5
                st.caption(f"{item['title']} - {item['rating']}⭐")
        else:
            st.caption("No ratings yet.")
            
        st.markdown("---")
        st.header("🕒 Recently Viewed")
        if st.session_state.history:
              for i, hist_id in enumerate(reversed(st.session_state.history)):
                movie_row = movies[movies["movie_id"] == hist_id].iloc[0]
                hist_title = movie_row["title"]
                hist_poster = fetch_poster(hist_id)
                # Create a container for each history item
                if hist_poster:
                     st.image(hist_poster, width=100)
                if st.button(hist_title, key=f"hist_{hist_id}_{i}", use_container_width=True):
                    st.session_state.mode = "search"
                    st.session_state.selected_movie = hist_title
                    st.rerun()
        else:
            st.write("No history yet.")

    # ------------------------------
    # Real-Time Trending (Taste-Aware)
    # ------------------------------
    st.subheader("📈 Real-Time Trending")
    
    col_t1, col_t2 = st.columns([1, 4])
    with col_t1:
        time_window = st.select_slider(
            "Time Window",
            options=["day", "week"],
            value="week",
            format_func=lambda x: "Today" if x == "day" else "This Week"
        )
    
    trending_raw = get_trending_movies(time_window)
    
    # Taste-Aware Ranking
    with st.spinner("Personalizing specific trends based on your taste..."):
        # We process 'trending_raw' to re-order if we have user history
        # We only take top 10 from the re-ranked list to display
        personalized_trending = hybrid_engine.rank_trending_movies(trending_raw, st.session_state.user_id)
        final_trending_display = personalized_trending[:5]

    t_cols = st.columns(5)
    for idx, movie in enumerate(final_trending_display):
        with t_cols[idx]:
             if movie.get("poster"):
                 st.image(movie["poster"], use_container_width=True)
             st.caption(movie['title'])
             
    if final_trending_display != trending_raw[:5]:
        st.caption("✨ These trending movies are sorted based on your personal taste profile!")
    else:
        st.caption("Rate more movies to see personalized trending sorting!")

    st.markdown("---")

    # ------------------------------
    # "Recommended For You" Section (Cold Start / Personalization)
    # ------------------------------
    st.subheader("🔥 Recommended for You (Collaborative)")
    
    # If new user (no ratings), show trending or popular. If ratings exist, show CF.
    # Note: get_collaborative_recommendations returns empty if no predictions found or no history
    personal_recs = hybrid_engine.get_collaborative_recommendations(st.session_state.user_id, top_n=5)
    
    if personal_recs:
        # Show personalized
        cols = st.columns(5)
        for idx, (rid, score) in enumerate(list(personal_recs.items())[:5]):
             with cols[idx]:
                poster = fetch_poster(rid)
                try:
                    title = movies[movies.movie_id == rid].iloc[0].title
                    st.image(poster, use_container_width=True)
                    st.caption(f"{title}")
                except:
                    pass
    else:
        st.info("Start rating movies in the sidebar to populate this section!")

    st.markdown("---")

    # ------------------------------
    # Main Search / Hybrid Section
    # ------------------------------
    st.subheader("⚙️ Explore & Search")
    rec_method = st.radio(
        "Choose Recommendation Method:",
        ("Content-Based", "Collaborative Filtering (SVD)", "Hybrid Approach"),
        horizontal=True
    )

    alpha_val = 0.5
    if rec_method == "Hybrid Approach":
        alpha_val = st.slider("Hybrid Weight (Alpha)", 0.0, 1.0, 0.5, 
                help="0.0 = Pure Collaborative, 1.0 = Pure Content-Based")

    st.markdown("<br>", unsafe_allow_html=True)

    col_search, col_spacer, col_surprise = st.columns([3, 1, 2])

    with col_search:
        st.subheader("🔍 Search for a Movie")
        selected_movie = st.selectbox("Type to search...", movies["title"].values, key="select_movie")
        if st.button("Show Details & Recommendations", key="show_details"):
            st.session_state.mode = "search"
            st.session_state.selected_movie = selected_movie
            # Reset surprise state
            st.session_state.random_movie = None
            st.rerun()

    with col_surprise:
        st.subheader("🎭 Let the Algorithm Decide!")
        if st.button("Surprise Me!", key="surprise_me"):
            st.session_state.mode = "surprise"
            st.session_state.random_movie = get_random_movie()
            st.rerun()

    # ------------------------------
    # Logic to Display Details
    # ------------------------------
    if st.session_state.mode:
        movie_title = None
        details = None
        trailer_url = None
        movie_id = None
        
        if st.session_state.mode == "search":
             movie_title = st.session_state.selected_movie
             movie_row = movies[movies["title"] == movie_title].iloc[0]
             movie_id = movie_row.movie_id
        elif st.session_state.mode == "surprise" and st.session_state.random_movie:
             movie_title = st.session_state.random_movie["title"]
             movie_id = st.session_state.random_movie["movie_id"]

        if movie_id:
            update_history(movie_id)
            details = get_movie_details(movie_id)
            trailer_url = fetch_trailer(movie_id)

            st.markdown("<div style='border-top: 2px solid #eee; margin: 2rem 0;'></div>", unsafe_allow_html=True)
            st.markdown(f"<h2>🎬 Details for: <span style='color: #FF4B4B;'>{movie_title}</span></h2>", unsafe_allow_html=True)

            # Details Layout
            detail_col_left, detail_col_right = st.columns([1, 2])
            with detail_col_left:
                poster = fetch_poster(movie_id)
                if poster:
                    st.image(poster, use_container_width=True)
            with detail_col_right:
                if details:
                    st.markdown("#### Ratings & Runtime")
                    info_cols = st.columns([1, 1, 1])
                    with info_cols[0]:
                        rating = details.get('rating', 'N/A')
                        st.markdown(f"**Rating:** <span style='color:green;'>{rating}</span>/10", unsafe_allow_html=True)
                    with info_cols[1]:
                         st.markdown(f"**Votes:** {details.get('vote_count', 'N/A')}")
                    with info_cols[2]:
                        st.markdown(f"**Runtime:** {details.get('runtime', 'N/A')} mins")
                    
                    st.write(details.get("overview", "N/A"))
                    st.text(f"Genres: {details.get('genres', 'N/A')}")
                    st.text(f"Cast: {', '.join([c['name'] for c in details.get('cast', [])])}")
                
                if trailer_url:
                    st.video(trailer_url)

            # Recommendations Logic
            st.markdown("### 🚀 Recommendations")
            with st.spinner("Calculating..."):
                recommendations = []
                
                if rec_method == "Content-Based":
                     for r in recommend(movie_title):
                         recommendations.append(r)
                
                elif rec_method == "Collaborative Filtering (SVD)":
                    rec_dict = hybrid_engine.get_collaborative_recommendations(st.session_state.user_id, top_n=5)
                    for rid in rec_dict.keys():
                        try:
                            rtitle = movies[movies.movie_id == rid].iloc[0].title
                            recommendations.append({
                                "title": rtitle,
                                "poster": fetch_poster(rid),
                                "trailer": fetch_trailer(rid)
                            })
                        except: pass
                
                elif rec_method == "Hybrid Approach":
                    rec_data = hybrid_engine.hybrid_recommendation(st.session_state.user_id, movie_title, alpha=alpha_val, top_n=5)
                    for r in rec_data:
                         recommendations.append({
                            "title": r['title'],
                            "poster": fetch_poster(r['movie_id']),
                            "trailer": fetch_trailer(r['movie_id'])
                        })

            # Display Recs
            rc1, rc2, rc3, rc4, rc5 = st.columns(5)
            cols = [rc1, rc2, rc3, rc4, rc5]
            for idx, rec in enumerate(recommendations[:5]):
                 with cols[idx]:
                     if rec['poster']: st.image(rec['poster'], use_container_width=True)
                     st.caption(rec['title'])

# ------------------------------
# Main App Flow
# ------------------------------
if st.session_state.logged_in:
    dashboard_page()
else:
    login_page()


# ------------------------------
# Footer
# ------------------------------
st.markdown("<div style='border-top: 2px solid #eee; margin: 2rem 0;'></div>", unsafe_allow_html=True)
