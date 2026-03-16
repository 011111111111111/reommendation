from flask import Flask, request, jsonify
import torch
import pickle
import pandas as pd
import numpy as np
from flask_cors import CORS
import os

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

    song_name = request.args.get("song", "").lower()

    matches = [
        song for song in song_to_index.keys()
        if isinstance(song, str) and song_name in song.lower()
    ]

    if len(matches) == 0:
        return jsonify({"error": "Song not found"})

    selected_song = matches[0]
    song_index = song_to_index[selected_song]

    similar_items = als_model.similar_items(song_index, N=50)

    candidate_indices = [
        int(item[0]) for item in similar_items if int(item[0]) != song_index
    ]

    with torch.no_grad():

        user = torch.zeros(len(candidate_indices), dtype=torch.long)
        songs = torch.tensor(candidate_indices, dtype=torch.long)

        scores = model(user, songs).squeeze().numpy()

    ranked_indices = np.argsort(scores)[::-1]

    recommendations = []

    for i in ranked_indices:
        idx = candidate_indices[i]
        if idx in index_to_song:
            recommendations.append(index_to_song[idx])
        if len(recommendations) == 5:
            break

    if len(recommendations) < 5:

        all_indices = list(index_to_song.keys())

        np.random.shuffle(all_indices)

        for idx in all_indices:
            song = index_to_song[idx]
            if song not in recommendations and song != selected_song:
                recommendations.append(song)
            if len(recommendations) == 5:
                break

    return jsonify({
        "input_song": selected_song,
        "recommendations": recommendations
    })


if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(debug=True, port=5000)