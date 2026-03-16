from flask import Flask, request, jsonify
import torch
import pickle
import pandas as pd
import numpy as np
from flask_cors import CORS
import os
import random
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

df = pd.read_csv(os.path.join(MODEL_DIR, "spotify_processed_dataset.csv"))

with open(os.path.join(MODEL_DIR, "song_mappings.pkl"), "rb") as f:
    mappings = pickle.load(f)

song_to_index = mappings["song_to_index"]
index_to_song = mappings["index_to_song"]

with open(os.path.join(MODEL_DIR, "als_model.pkl"), "rb") as f:
    als_model = pickle.load(f)


class NeuralRecommender(torch.nn.Module):

    def __init__(self, num_users, num_songs, embedding_dim=64):
        super().__init__()

        self.user_embedding = torch.nn.Embedding(num_users, embedding_dim)
        self.song_embedding = torch.nn.Embedding(num_songs, embedding_dim)

        self.fc = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim * 2, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1)
        )

    def forward(self, user, song):

        user_emb = self.user_embedding(user)
        song_emb = self.song_embedding(song)

        x = torch.cat([user_emb, song_emb], dim=1)

        return self.fc(x)


num_users = 5000
num_songs = len(df)

model = NeuralRecommender(num_users, num_songs)

model.load_state_dict(
    torch.load(
        os.path.join(MODEL_DIR, "spotify_deep_recommender_model.pth"),
        map_location=torch.device("cpu")
    )
)

model.eval()


@app.route("/recommend", methods=["GET"])
def recommend():

    query = request.args.get("song", "").lower().strip()

    # ---------- SONG SEARCH ----------
    matches = [
        song for song in song_to_index.keys()
        if isinstance(song, str) and query in song.lower()
    ]

    if len(matches) > 0:

        selected_song = matches[0]
        song_index = song_to_index[selected_song]

        similar_items = als_model.similar_items(song_index, N=100)

        candidate_indices = []

        for item in similar_items:

            idx = int(item[0])

            if idx != song_index and idx not in candidate_indices:
                candidate_indices.append(idx)

        if len(candidate_indices) < 20:

            all_indices = list(index_to_song.keys())

            random.shuffle(all_indices)

            for idx in all_indices:

                if idx != song_index and idx not in candidate_indices:
                    candidate_indices.append(idx)

                if len(candidate_indices) >= 100:
                    break

        with torch.no_grad():

            song_embeddings = model.song_embedding.weight.detach().numpy()

        input_embedding = song_embeddings[song_index].reshape(1, -1)

        candidate_embeddings = song_embeddings[candidate_indices]

        similarities = cosine_similarity(input_embedding, candidate_embeddings)[0]

        ranked = np.argsort(similarities)[::-1]

        recommendations = []

        for i in ranked:

            idx = candidate_indices[i]

            if idx in index_to_song:
                recommendations.append(index_to_song[idx])

            if len(recommendations) == 5:
                break

        return jsonify({
            "type": "song",
            "input_song": selected_song,
            "recommendations": recommendations
        })

    # ---------- GENRE SEARCH ----------
    genre_matches = df[df["track_genre"].str.lower() == query]

    if len(genre_matches) > 0:

        genre_matches = genre_matches.sort_values("popularity", ascending=False)

        recommendations = genre_matches["track_name"].drop_duplicates().head(5).tolist()

        return jsonify({
            "type": "genre",
            "input_genre": query,
            "recommendations": recommendations
        })

    return jsonify({"error": "Song or genre not found"})


if __name__ == "__main__":

    print("Starting Flask server...")

    app.run(debug=True, port=5000)