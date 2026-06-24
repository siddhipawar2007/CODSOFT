import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Convert genres into vectors
cv = CountVectorizer()
vectors = cv.fit_transform(movies["genre"])

# Calculate similarity matrix
similarity = cosine_similarity(vectors)

# Recommendation function
def recommend(movie_name):
    if movie_name not in movies["title"].values:
        print("Movie not found!")
        return

    index = movies[movies["title"] == movie_name].index[0]

    distances = list(enumerate(similarity[index]))

    # Sort according to similarity score
    recommended_movies = sorted(
        distances,
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    print(f"\nMovies similar to '{movie_name}':\n")

    for i in recommended_movies:
        print(movies.iloc[i[0]].title)

# User input
movie = input("Enter a movie name: ")
recommend(movie)