# 🎵 Spotify Mood Predictor

A Machine Learning-based web application that predicts the mood of a song using its audio features.

## 📌 Overview
This project uses the Spotify Tracks dataset to classify songs into moods such as:
- 😊 Happy
- 😢 Sad
- ⚡ Angry
- 😌 Calm

The model analyzes key audio features like danceability, energy, valence, and tempo to determine the emotional vibe of a song.

## ⚙️ Model Details
- Algorithm: Random Forest Classifier
- Feature Engineering: Mood labels created using valence and energy combinations
- Approach: Supervised learning with custom-labeled data

## 🎚️ Features Used
- Danceability
- Energy
- Loudness
- Speechiness
- Acousticness
- Instrumentalness
- Liveness
- Valence
- Tempo

## 🚀 Features of the App
- Interactive sliders for user input
- Real-time mood prediction
- Clean and intuitive UI built using Streamlit

## 🛠️ Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

## 🌐 Live Demo
http://localhost:8505/
## 📊 Dataset
Dataset sourced from Kaggle - Spotify Tracks Dataset

## 💡 Key Insight
Valence (positivity) and Energy (intensity) are the most influential features in determining a song's mood, aligning with real-world music perception.

---

✨ This project demonstrates how machine learning can be applied to understand and classify music emotions in an interactive way.
