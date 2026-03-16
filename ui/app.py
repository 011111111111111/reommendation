import streamlit as st
import requests

st.set_page_config(page_title=" Recommender", page_icon="🎧")

st.title("🎧 Song Recommender")

st.write("Enter a song name to get recommendations.")

song_name = st.text_input("Song Genre")

if st.button("Recommend Songs"):

    if song_name.strip() == "":
        st.warning("Please enter a song genre")

    else:
        try:
            url = f"http://127.0.0.1:5000/recommend?song={song_name}"

            response = requests.get(url)

            data = response.json()

            if "recommendations" in data:

                # show the matched song
                st.subheader(f"Recommendations for: {data['input_song']}")

                for song in data["recommendations"]:
                    st.write("🎵", song)

            else:
                st.error(data.get("error", "Unknown error"))

        except Exception as e:
            st.error("Backend server is not running")