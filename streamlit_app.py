import math
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Predict Podcast Listening Time",
    page_icon="🎧",
    layout="centered",
)

# =========================================================
# PATH SETTINGS
# =========================================================
# Current file: src/streamlit_app.py
# parent      : src/
# parent.parent -> repo root

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "final_model_podcast.pkl"
FEATURES_PATH = BASE_DIR / "model_features_podcast.pkl"


# =========================================================
# LOAD MODEL + FEATURES
# =========================================================
@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(FEATURES_PATH, "rb") as f:
        model_features = pickle.load(f)

    return model, model_features


# =========================================================
# HELPER FUNCTIONS
# =========================================================
def safe_divide(a, b):
    if b in [0, None]:
        return 0
    return a / b


def build_feature_row(
    input_id,
    podcast_name,
    genre,
    episode_length,
    host_popularity,
    publication_day,
    publication_time,
    guest_popularity,
    guest_missing,
    number_of_ads,
    episode_number,
    model_features,
):
    day_map = {
        "Monday": 0,
        "Tuesday": 1,
        "Wednesday": 2,
        "Thursday": 3,
        "Friday": 4,
        "Saturday": 5,
        "Sunday": 6,
    }

    if guest_missing:
        guest_value = 0.0
        guest_missing_flag = 1
    else:
        guest_value = float(guest_popularity)
        guest_missing_flag = 0

    publication_day_num = day_map[publication_day]
    publication_time_num = int(publication_time)

    host_guest_interaction = float(host_popularity) * guest_value
    total_popularity = float(host_popularity) + guest_value
    guest_host_ratio = safe_divide(guest_value, float(host_popularity) if float(host_popularity) != 0 else 1)
    ads_per_minute = safe_divide(int(number_of_ads), float(episode_length) if float(episode_length) != 0 else 1)
    popularity_per_minute = safe_divide(total_popularity, float(episode_length) if float(episode_length) != 0 else 1)
    ads_interaction = int(number_of_ads) * float(episode_length)

    day_sin = math.sin(2 * math.pi * publication_day_num / 7)
    day_cos = math.cos(2 * math.pi * publication_day_num / 7)

    time_sin = math.sin(2 * math.pi * publication_time_num / 24)
    time_cos = math.cos(2 * math.pi * publication_time_num / 24)

    row = {
        "id": int(input_id),
        "Episode_Length_minutes": float(episode_length),
        "Host_Popularity_percentage": float(host_popularity),
        "Publication_Day": int(publication_day_num),
        "Publication_Time": int(publication_time_num),
        "Guest_Popularity_percentage": float(guest_value),
        "Number_of_Ads": int(number_of_ads),
        "Guest_Popularity_missing": int(guest_missing_flag),
        "Episode_Number": int(episode_number),
        "Host_Guest_Interaction": float(host_guest_interaction),
        "Total_Popularity": float(total_popularity),
        "Guest_Host_Ratio": float(guest_host_ratio),
        "Ads_per_Minute": float(ads_per_minute),
        "Popularity_per_Minute": float(popularity_per_minute),
        "Ads_Interaction": float(ads_interaction),
        "Day_sin": float(day_sin),
        "Day_cos": float(day_cos),
        "Time_sin": float(time_sin),
        "Time_cos": float(time_cos),
    }

    # One-hot placeholders
    for feature in model_features:
        if feature.startswith("Podcast_Name_"):
            row[feature] = 0
        elif feature.startswith("Genre_"):
            row[feature] = 0

    # Activate selected category if present
    podcast_col = f"Podcast_Name_{podcast_name}"
    genre_col = f"Genre_{genre}"

    if podcast_col in model_features:
        row[podcast_col] = 1

    if genre_col in model_features:
        row[genre_col] = 1

    df = pd.DataFrame([row])

    # Add any missing columns from training
    for feature in model_features:
        if feature not in df.columns:
            df[feature] = 0

    # Reorder exactly as training
    df = df[model_features]

    return df


# =========================================================
# MAIN APP
# =========================================================
def main():
    st.title("🎧 Predict Podcast Listening Time")
    st.markdown("Enter the podcast episode details below to estimate listening time.")

    st.caption(f"Model path: {MODEL_PATH}")
    st.caption(f"Features path: {FEATURES_PATH}")

    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}")
        st.stop()

    if not FEATURES_PATH.exists():
        st.error(f"Feature file not found: {FEATURES_PATH}")
        st.stop()

    try:
        model, model_features = load_artifacts()
    except Exception as e:
        st.error(f"Model files could not be loaded: {e}")
        st.stop()

    podcast_names = sorted(
        [
            f.replace("Podcast_Name_", "")
            for f in model_features
            if str(f).startswith("Podcast_Name_")
        ]
    )

    genres = sorted(
        [
            f.replace("Genre_", "")
            for f in model_features
            if str(f).startswith("Genre_")
        ]
    )

    if not podcast_names:
        podcast_names = ["Unknown"]

    if not genres:
        genres = ["Unknown"]

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            input_id = st.number_input("ID", min_value=1, value=1, step=1)
            podcast_name = st.selectbox("Podcast Name", podcast_names)
            genre = st.selectbox("Genre", genres)
            episode_length = st.number_input(
                "Episode Length (minutes)",
                min_value=1.0,
                value=45.0,
                step=1.0,
            )
            host_popularity = st.slider(
                "Host Popularity (%)",
                min_value=0.0,
                max_value=100.0,
                value=65.0,
                step=1.0,
            )

        with col2:
            publication_day = st.selectbox(
                "Publication Day",
                ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            )
            publication_time = st.slider(
                "Publication Time (hour)",
                min_value=0,
                max_value=23,
                value=10,
                step=1,
            )
            guest_missing = st.checkbox("Guest Popularity Missing", value=False)
            guest_popularity = st.slider(
                "Guest Popularity (%)",
                min_value=0.0,
                max_value=100.0,
                value=50.0,
                step=1.0,
                disabled=guest_missing,
            )
            number_of_ads = st.number_input("Number of Ads", min_value=0, value=2, step=1)
            episode_number = st.number_input("Episode Number", min_value=1, value=10, step=1)

        submitted = st.form_submit_button("Predict Listening Time")

    if submitted:
        try:
            input_df = build_feature_row(
                input_id=input_id,
                podcast_name=podcast_name,
                genre=genre,
                episode_length=episode_length,
                host_popularity=host_popularity,
                publication_day=publication_day,
                publication_time=publication_time,
                guest_popularity=guest_popularity,
                guest_missing=guest_missing,
                number_of_ads=number_of_ads,
                episode_number=episode_number,
                model_features=model_features,
            )

            prediction = model.predict(input_df)[0]

            st.success(f"Estimated Listening Time: {prediction:.2f} minutes")

            with st.expander("See generated model input"):
                st.dataframe(input_df, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")


if __name__ == "__main__":
    main()