# Import Libraries

import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression


# Load data

users = pd.read_csv("users.csv")
feedback = pd.read_csv("feedback.csv")


# UI

st.title("Intelligent Profile Matching System")

st.write(
    "Find profiles that are most similar to your "
    "professional and personal interests."
)


# User Input

st.header("Enter Your Profile")

professional_summary = st.text_area("Professional Summary",placeholder=("Example: Python developer with experience in machine learning..."))
about_me = st.text_area("About Me",placeholder=("Example: I enjoy learning new technologies and working in teams..."))

mbti = st.selectbox(
    "MBTI",
    [
        "",
        "INTJ", "INTP", "ENTJ", "ENTP",
        "INFJ", "INFP", "ENFJ", "ENFP",
        "ISTJ", "ISFJ", "ESTJ", "ESFJ",
        "ISTP", "ISFP", "ESTP", "ESFP"
    ]
)

n = st.slider("Number of Matches",min_value=1,max_value=10,value=3)


# MBTI score function

def mbti_score(user_mbti, candidate_mbti):

    if not user_mbti or not candidate_mbti:
        return 0.0

    if len(user_mbti) != 4 or len(candidate_mbti) != 4:
        return 0.0

    same_letters = sum(
        user_mbti[i] == candidate_mbti[i]
        for i in range(4)
    )

    return same_letters / 4


# Feedback model

def train_feedback_model(feedback_data):

    feature_columns = [
        "professional_similarity",
        "about_similarity",
        "mbti_similarity"
    ]

    training_data = feedback_data.dropna(subset=feature_columns + ["action"]).copy()
    training_data["action"] = pd.to_numeric(training_data["action"],errors="coerce")
    training_data = training_data.dropna(subset=["action"])
    training_data["action"] = (training_data["action"].astype(int))

    X = training_data[feature_columns]
    y = training_data["action"]

    model = LogisticRegression(random_state=42)
    model.fit(X, y)

    return model


# Find matches button

if st.button(
    "Find Matches",
    type="primary"
):

# Validation

    if (
        professional_summary.strip() == ""
        and about_me.strip() == ""
        and mbti == ""
    ):
        st.warning(
            "Please enter at least one profile detail."
        )
        st.stop()


# Professional similarity

    professional_text = (users["professional_summary"].tolist() + [professional_summary])

    professional_vectorizer = TfidfVectorizer(stop_words="english")

    professional_vectors = (professional_vectorizer.fit_transform(professional_text))

    professional_similarity = cosine_similarity(
        professional_vectors[-1],
        professional_vectors[:-1]
    )[0]


# About similarity

    about_text = (users["about_me"].tolist() + [about_me])

    about_vectorizer = TfidfVectorizer(stop_words="english")

    about_vectors = (about_vectorizer.fit_transform(about_text))

    about_similarity = cosine_similarity(
        about_vectors[-1],
        about_vectors[:-1]
    )[0]


# MBTI similarity

    mbti_similarity = []

    for candidate_mbti in users["mbti"]:

        score = mbti_score(
            mbti,
            candidate_mbti
        )

        mbti_similarity.append(score)



    users["professional_similarity"] = (professional_similarity)

    users["about_similarity"] = (about_similarity)

    users["mbti_similarity"] = (mbti_similarity)



    users["base_match_score"] = (
        users["professional_similarity"] * 0.40
        +
        users["about_similarity"] * 0.30
        +
        users["mbti_similarity"] * 0.30
    )


# Model Training

    feedback_model = train_feedback_model(feedback)

# Combine Similarity + ML Prediction

    if feedback_model is not None:

        feature_columns = ["professional_similarity","about_similarity","mbti_similarity"]

        X_candidates = users[feature_columns]

        users["feedback_probability"] = (
            feedback_model.predict_proba(
                X_candidates
            )[:, 1]
        )

        users["match_score"] = (users["base_match_score"] * 0.50 + users["feedback_probability"] * 0.50)
        st.success("Feedback ML model is active.")

    else:

        users["feedback_probability"] = (users["base_match_score"])
        users["match_score"] = (users["base_match_score"])

        st.info(
            "ML feedback model is not active yet. "
            "Give at least 5 feedback records with "
            "both Accept and Reject examples."
        )


    users["match_score"] = (
        users["match_score"]
        .clip(0, 1)
    )

    results = (
        users
        .sort_values(
            "match_score",
            ascending=False
        )
        .head(n)
    )

    st.session_state["results"] = results


# Results Display

if "results" in st.session_state:

    results = st.session_state["results"]
    st.header("Top Matches")


    for rank, (_, row) in enumerate(
        results.iterrows(),
        start=1
    ):

        st.subheader(
            f"#{rank} - {row['user_id']}"
        )


# Match score

        st.metric(
            "Match Score",
            f"{row['match_score'] * 100:.2f}%"
        )


# Profiles

        st.write("Professional Summary:")
        st.write(row["professional_summary"])

        st.write("About Me:")
        st.write(row["about_me"])

        st.write(f"**MBTI:** {row['mbti']}")


        st.write(
            f"Professional Similarity: "
            f"{row['professional_similarity'] * 100:.2f}%"
        )

        st.write(
            f"About Me Similarity: "
            f"{row['about_similarity'] * 100:.2f}%"
        )

        st.write(
            f"MBTI Similarity: "
            f"{row['mbti_similarity'] * 100:.2f}%"
        )


        if "feedback_probability" in row:

            st.write(
                f"ML Acceptance Probability: "
                f"{row['feedback_probability'] * 100:.2f}%"
            )


# Feedback Buttons

            if st.button(
                "👍 Accept",
                key=f"accept_{row['user_id']}"
            ):

                new_feedback = pd.DataFrame({

                    "user_id": [
                        "current_user"
                    ],

                    "matched_user_id": [
                        row["user_id"]
                    ],

                    "professional_similarity": [
                        row["professional_similarity"]
                    ],

                    "about_similarity": [
                        row["about_similarity"]
                    ],

                    "mbti_similarity": [
                        row["mbti_similarity"]
                    ],

                    "action": [
                        1
                    ]
                })


                feedback = pd.concat(
                    [
                        feedback,
                        new_feedback
                    ],
                    ignore_index=True
                )


                feedback.to_csv(
                    "feedback.csv",
                    index=False
                )


                st.success(
                    "Accepted! Feedback saved."
                )

                st.rerun()


            if st.button(
                "👎 Reject",
                key=f"reject_{row['user_id']}"
            ):

                new_feedback = pd.DataFrame({

                    "user_id": [
                        "current_user"
                    ],

                    "matched_user_id": [
                        row["user_id"]
                    ],

                    "professional_similarity": [
                        row["professional_similarity"]
                    ],

                    "about_similarity": [
                        row["about_similarity"]
                    ],

                    "mbti_similarity": [
                        row["mbti_similarity"]
                    ],

                    "action": [
                        0
                    ]
                })


                feedback = pd.concat(
                    [
                        feedback,
                        new_feedback
                    ],
                    ignore_index=True
                )


                feedback.to_csv(
                    "feedback.csv",
                    index=False
                )


                st.info(
                    "Rejected! Feedback saved."
                )

                st.rerun()


        st.divider()


# Feedback status
st.sidebar.header("Feedback Data")

st.sidebar.write(f"Total Feedback: {len(feedback)}")

if "action" in feedback.columns:

    accepted = (
        pd.to_numeric(
            feedback["action"],
            errors="coerce"
        ) == 1
    ).sum()

    rejected = (
        pd.to_numeric(
            feedback["action"],
            errors="coerce"
        ) == 0
    ).sum()

else:
    accepted = 0
    rejected = 0


st.sidebar.write(f"Accepted: {accepted}")
st.sidebar.write(f"Rejected: {rejected}")
