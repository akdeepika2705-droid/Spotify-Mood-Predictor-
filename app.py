import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


st.set_page_config(page_title="Spotify Mood Predictor", layout="wide")


st.markdown("""
    <div style="display: flex; align-items: center; justify-content: center; gap: 15px;">
        <img src="https://upload.wikimedia.org/wikipedia/commons/1/19/Spotify_logo_without_text.svg" width="60">
        <h1 style="margin: 0; color: #1DB954;">Spotify Mood Predictor 🎵</h1>
    </div>
    <p style="text-align: center; color: gray;">
        Predict the emotional vibe of a song using audio features
    </p>
""", unsafe_allow_html=True)

st.markdown("---")


@st.cache_data
def load_data():
    df = pd.read_csv("dataset.csv")
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    df = df[df["duration_ms"] > 0]
    df = df[df["tempo"] > 0]
    return df

df = load_data()

def assign_mood(row):
    v = row["valence"]
    e = row["energy"]
    if v >= 0.5 and e >= 0.5:
        return "Happy"
    elif v < 0.5 and e < 0.5:
        return "Sad"
    elif v < 0.5 and e >= 0.5:
        return "Angry"
    else:
        return "Calm"

df["mood"] = df.apply(assign_mood, axis=1)


FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness",
    "valence", "tempo"
]

X = df[FEATURES]
y = df["mood"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)


@st.cache_resource
def train_model(X, y):
    model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
    model.fit(X, y)
    return model

model = train_model(X, y_encoded)


st.subheader("🎚️ Adjust Song Features")

col1, col2, col3 = st.columns(3)

with col1:
    danceability = st.slider("Danceability 💃", 0.0, 1.0, 0.5)
    energy = st.slider("Energy ⚡", 0.0, 1.0, 0.5)
    valence = st.slider("Valence 😊", 0.0, 1.0, 0.5)

with col2:
    loudness = st.slider("Loudness 🔊", -60.0, 0.0, -10.0)
    tempo = st.slider("Tempo 🎼", 50.0, 200.0, 120.0)
    liveness = st.slider("Liveness 🎤", 0.0, 1.0, 0.2)

with col3:
    speechiness = st.slider("Speechiness 🗣️", 0.0, 1.0, 0.05)
    acousticness = st.slider("Acousticness 🎸", 0.0, 1.0, 0.3)
    instrumentalness = st.slider("Instrumentalness 🎻", 0.0, 1.0, 0.0)

st.markdown("---")


if st.button("🎯 Predict Mood"):
    input_data = np.array([[danceability, energy, loudness, speechiness,
                            acousticness, instrumentalness, liveness,
                            valence, tempo]])

    prediction = model.predict(input_data)
    mood = le.inverse_transform(prediction)[0]

    # Mood Styling
    if mood == "Happy":
        st.success(f"😊 Mood: {mood}")
    elif mood == "Sad":
        st.warning(f"😢 Mood: {mood}")
    elif mood == "Angry":
        st.error(f"⚡ Mood: {mood}")
    else:
        st.info(f"😌 Mood: {mood}")

