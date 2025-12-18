import pandas as pd
import numpy as np
import os
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import ast

class HybridRecommender:
    def __init__(self, movie_filepath='model_files/movie_list.pkl', similarity_filepath='model_files/similarity.pkl', ratings_filepath='Dataset/ratings_small.csv'):
        self.ratings_filepath = ratings_filepath
        self.movies = pickle.load(open(movie_filepath, 'rb'))
        self.content_similarity = pickle.load(open(similarity_filepath, 'rb'))
        
        # Load or Create Ratings Data
        self.load_or_create_ratings()
        
        # Load User Data
        self.users_filepath = 'Dataset/users.csv'
        self.load_users()

        # Train SVD Model
        self.train_model()

    def load_or_create_ratings(self):
        if os.path.exists(self.ratings_filepath):
            self.ratings = pd.read_csv(self.ratings_filepath)
        else:
            print("Creating synthetic ratings data...")
            # Create synthetic data: 100 users, rating ~20 random movies each
            users = range(1, 101)
            movie_ids = self.movies['movie_id'].values
            
            data = []
            for user in users:
                # User rates between 10 and 30 movies
                num_ratings = np.random.randint(10, 31)
                rated_movies = np.random.choice(movie_ids, num_ratings, replace=False)
                for mid in rated_movies:
                    # Random rating between 3 and 5 (biased towards liking)
                    rating = np.random.choice([3, 4, 5], p=[0.2, 0.4, 0.4]) 
                    data.append([user, mid, rating])
            
            self.ratings = pd.DataFrame(data, columns=['userId', 'movieId', 'rating'])
            self.ratings.to_csv(self.ratings_filepath, index=False)
            print(f"Synthetic ratings saved to {self.ratings_filepath}")

            self.ratings = pd.DataFrame(data, columns=['userId', 'movieId', 'rating'])
            self.ratings.to_csv(self.ratings_filepath, index=False)
            print(f"Synthetic ratings saved to {self.ratings_filepath}")

    def load_users(self):
        if os.path.exists(self.users_filepath):
            self.users = pd.read_csv(self.users_filepath)
        else:
            self.users = pd.DataFrame(columns=['user_id', 'username'])
            # Create a mock user for demo
            self.users.loc[0] = [999, "DemoUser"]
            self.users.to_csv(self.users_filepath, index=False)

    def get_or_create_user(self, username):
        # Check if exists
        user_row = self.users[self.users['username'] == username]
        if not user_row.empty:
            return int(user_row.iloc[0]['user_id'])
        
        # Create new
        new_id = self.users['user_id'].max() + 1 if not self.users.empty else 1
        new_user = pd.DataFrame([[new_id, username]], columns=['user_id', 'username'])
        self.users = pd.concat([self.users, new_user], ignore_index=True)
        self.users.to_csv(self.users_filepath, index=False)
        return int(new_id)

    def get_user_rated_movies(self, user_id):
        user_ratings = self.ratings[self.ratings['userId'] == user_id]
        results = []
        for _, row in user_ratings.iterrows():
            movie_id = row['movieId']
            try:
                title = self.movies[self.movies['movie_id'] == movie_id].iloc[0].title
                results.append({'title': title, 'rating': row['rating']})
            except:
                pass
        return results

    def add_user_rating(self, user_id, movie_title, rating):
        # Find movie_id
        try:
            movie_id = self.movies[self.movies['title'] == movie_title].iloc[0].movie_id
        except IndexError:
            return False, "Movie not found"

        # Check if already rated
        existing_mask = (self.ratings['userId'] == user_id) & (self.ratings['movieId'] == movie_id)
        if existing_mask.any():
            self.ratings.loc[existing_mask, 'rating'] = rating
        else:
            new_row = {'userId': user_id, 'movieId': movie_id, 'rating': rating}
            self.ratings = pd.concat([self.ratings, pd.DataFrame([new_row])], ignore_index=True)
        
        # Save and Retrain
        self.ratings.to_csv(self.ratings_filepath, index=False)
        self.train_model() # Retrain instantly for demo purposes (usually would be async)
        return True, "Rating submitted successfully!"

    def train_model(self):
        # Create Pivot Table: Users x Movies
        self.user_movie_matrix = self.ratings.pivot_table(index='userId', columns='movieId', values='rating').fillna(0)
        
        # We need to ensure columns match our movie list (though SVD only cares about what's in matrix)
        # For simplicity, we just use the matrix as IS.
        
        # Transpose for SVD (Movies x Users) to find movie-movie similarity if needed, 
        # BUT for user-based recs, we usually decompose the matrix to approximate interactions.
        
        # Using TruncatedSVD for Dimensionality Reduction
        # Latent features = 20 (can be tuned)
        self.svd = TruncatedSVD(n_components=20, random_state=42)
        self.matrix_reduced = self.svd.fit_transform(self.user_movie_matrix) # Users x Latent
        self.corr_matrix = np.corrcoef(self.matrix_reduced) # User-User Similarity (approximated)
        
        # NOTE: With sklearn SVD, typical "predict_all" is: reconstructed = U * Sigma * Vt
        # self.svd.inverse_transform(self.matrix_reduced) approximates the original matrix
        self.reconstructed_matrix = self.svd.inverse_transform(self.matrix_reduced)
        self.reconstructed_df = pd.DataFrame(self.reconstructed_matrix, index=self.user_movie_matrix.index, columns=self.user_movie_matrix.columns)

    def get_collaborative_recommendations(self, user_id, top_n=10):
        # If user not in dataset (new user), return empty or fallback
        if user_id not in self.reconstructed_df.index:
            return {}

        # Get predicted ratings for this user
        user_predictions = self.reconstructed_df.loc[user_id].sort_values(ascending=False)
        
        # Filter movies already rated? Usually yes.
        rated_movies = self.ratings[self.ratings['userId'] == user_id]['movieId'].values
        
        recommendations = {}
        count = 0
        for movie_id, score in user_predictions.items():
            if movie_id not in rated_movies:
                recommendations[movie_id] = score # Normalized score 0-5 roughly
                count += 1
                if count >= top_n * 2: # Get extra candidates
                    break
        return recommendations

    def get_content_recommendations(self, movie_title, top_n=10):
        try:
            index = self.movies[self.movies['title'] == movie_title].index[0]
            distances = sorted(list(enumerate(self.content_similarity[index])), reverse=True, key=lambda x: x[1])
            
            recommendations = {}
            for i in distances[1:top_n+1]:
                movie_id = self.movies.iloc[i[0]].movie_id
                # Cosine similarity is 0-1
                recommendations[movie_id] = i[1] 
            return recommendations
        except Exception as e:
            print(f"Content Rec Error: {e}")
            return {}

    def hybrid_recommendation(self, user_id, selected_movie_title, alpha=0.5, top_n=10):
        # 1. Get Content Scores (based on selected movie)
        #    Score Range: 0.0 to 1.0
        content_scores = self.get_content_recommendations(selected_movie_title, top_n=50)
        
        # 2. Get Collaborative Scores (based on User ID)
        #    Score Range: Approx 1.0 to 5.0 (need to normalize to 0-1 for fair weight)
        collab_scores = self.get_collaborative_recommendations(user_id, top_n=50)
        
        # Normalize Collab Scores (Max rating is 5)
        for mid in collab_scores:
            collab_scores[mid] = collab_scores[mid] / 5.0

        # 3. Combine
        # Union of keys
        all_movie_ids = set(content_scores.keys()).union(set(collab_scores.keys()))
        
        hybrid_scores = []
        for mid in all_movie_ids:
            s_content = content_scores.get(mid, 0)
            s_collab = collab_scores.get(mid, 0)
            
            # Formula: Final = alpha * Content + (1-alpha) * Collab
            final_score = (alpha * s_content) + ((1 - alpha) * s_collab)
            
            hybrid_scores.append((mid, final_score))
        
        # 4. Sort and Return Details
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for mid, score in hybrid_scores[:top_n]:
            try:
                # Find movie details
                row = self.movies[self.movies['movie_id'] == mid].iloc[0]
                results.append({
                    "movie_id": mid,
                    "title": row.title,
                    "score": round(score, 3)
                })
            except IndexError:
                continue # Movie ID might exist in ratings but not in movie_list.pkl (rare)
                
        return results

    def get_user_profile(self, user_id):
        """
        Builds a profile of genres and keywords based on movies rated > 3.
        Returns: {'genres': {genre: count}, 'keywords': {keyword: count}}
        """
        user_ratings = self.ratings[(self.ratings['userId'] == user_id) & (self.ratings['rating'] > 3)]
        profile = {'genres': {}, 'keywords': {}}
        
        for _, row in user_ratings.iterrows():
            movie_id = row['movieId']
            try:
                # Get movie data
                movie_data = self.movies[self.movies['movie_id'] == movie_id].iloc[0]
                
                genres = movie_data.genres
                keywords = movie_data.keywords
                
                for g in genres:
                    profile['genres'][g] = profile['genres'].get(g, 0) + 1
                for k in keywords:
                    profile['keywords'][k] = profile['keywords'].get(k, 0) + 1
            except Exception as e:
                pass # Skip if movie data missing
                
        return profile

    def rank_trending_movies(self, trending_list, user_id):
        """
        Re-ranks a list of trending movies based on similarity to user profile.
        trending_list: List of dicts [{'title':..., 'movie_id':..., ...}]
        """
        profile = self.get_user_profile(user_id)
        
        if not profile['genres'] and not profile['keywords']:
            return trending_list # No profile data, return as is
            
        ranked_list = []
        for movie in trending_list:
            score = 0
            try:
                # Match title to local DB to get metadata (since Trending API result is minimal)
                local_data = self.movies[self.movies['title'] == movie['title']]
                if not local_data.empty:
                    data = local_data.iloc[0]
                    # Score by Genre Overlap
                    for g in data.genres:
                        score += profile['genres'].get(g, 0)
                    # Score by Keyword Overlap
                    for k in data.keywords:
                        score += profile['keywords'].get(k, 0)
            except:
                pass
            
            ranked_list.append((movie, score))
            
        # Sort by score descending
        ranked_list.sort(key=lambda x: x[1], reverse=True)
        return [x[0] for x in ranked_list]
