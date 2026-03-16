import streamlit as st
import requests
import pickle

st.set_page_config(page_title="Song Recommender", page_icon="🎧")

st.title("🎧 Song Recommender")

with open("models/song_mappings.pkl", "rb") as f:
    mappings = pickle.load(f)

song_list = []

for s in mappings["song_to_index"].keys():
    if isinstance(s, str):
        song_list.append(s)

search = st.text_input("Search Song")

matches = []

if search:

    for s in song_list:

        if search.lower() in s.lower():
            matches.append(s)

    matches = matches[:10]

selected_song = None

if len(matches) > 0:
    selected_song = st.selectbox("Matching Songs", matches)

if st.button("Recommend Songs"):

    if not selected_song:
        st.warning("Please search and select a song")

    else:

        try:

            url = f"http://127.0.0.1:5000/recommend?song={selected_song}"

            response = requests.get(url)

            data = response.json()

            if "recommendations" in data:

                st.subheader(f"Recommendations for: {data['input_song']}")

                for song in data["recommendations"]:
                    st.write("🎵", song)

            else:
                st.error(data.get("error", "Unknown error"))

        except:
            st.error("Backend server is not running")