"""
app.py - AI-Based Sign Language Recognition Studio
-------------------------------------------------
Summary:
An end-to-end, 100% open-source Sign Language Recognition application built with
Streamlit, scikit-learn, NumPy, Pandas, and Plotly. It extracts translation- and
scale-invariant geometric features from 21 3D hand keypoints, trains multiple ML
classifiers out of the box, supports live webcam/photo capture (via MediaPipe),
and includes an interactive 3D/2D Hand Landmark Studio & Sentence Builder.
"""

import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from features import HAND_CONNECTIONS, FINGER_NAMES, FINGER_INDICES
from model_pipeline import (
    MODEL_REGISTRY,
    MEDIAPIPE_AVAILABLE,
    load_dataset,
    train_sign_classifier,
    predict_from_landmarks,
    detect_landmarks_from_image,
)

# Page configuration
st.set_page_config(
    page_title="SignSense AI | Sign Language Recognition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_cached_data():
    return load_dataset("data")


@st.cache_resource
def get_trained_model(model_name: str, data_hash: int):
    df, _ = get_cached_data()
    return train_sign_classifier(df, model_name=model_name)


def plot_hand_skeleton(landmarks: np.ndarray, title: str = "21-Keypoint Hand Skeleton"):
    """Renders an interactive 2D/3D hand landmark skeleton using Plotly."""
    pts = np.asarray(landmarks).reshape(21, 3)
    # Invert Y so upright hand points upward in standard Cartesian view
    x = pts[:, 0]
    y = 1.0 - pts[:, 1]
    z = pts[:, 2]

    fig = go.Figure()

    # Draw bone connections
    for start, end in HAND_CONNECTIONS:
        fig.add_trace(
            go.Scatter(
                x=[x[start], x[end]],
                y=[y[start], y[end]],
                mode="lines",
                line=dict(color="#64748B", width=3),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Color-code joints by finger group
    colors = ["#0F172A"] + ["#2563EB"] * 4 + ["#059669"] * 4 + ["#D97706"] * 4 + ["#7C3AED"] * 4 + ["#DB2777"] * 4
    labels = [
        "0: WRIST",
        "1: THUMB_CMC", "2: THUMB_MCP", "3: THUMB_IP", "4: THUMB_TIP",
        "5: INDEX_MCP", "6: INDEX_PIP", "7: INDEX_DIP", "8: INDEX_TIP",
        "9: MIDDLE_MCP", "10: MIDDLE_PIP", "11: MIDDLE_DIP", "12: MIDDLE_TIP",
        "13: RING_MCP", "14: RING_PIP", "15: RING_DIP", "16: RING_TIP",
        "17: PINKY_MCP", "18: PINKY_PIP", "19: PINKY_DIP", "20: PINKY_TIP",
    ]

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers+text",
            marker=dict(size=10, color=colors, line=dict(width=1.5, color="white")),
            text=[str(i) for i in range(21)],
            textposition="top center",
            textfont=dict(size=9, color="#334155"),
            hovertext=[f"{labels[i]} (z={z[i]:.3f})" for i in range(21)],
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        xaxis=dict(range=[0.05, 0.95], showgrid=True, gridcolor="#F1F5F9", zeroline=False, title="Normalized X"),
        yaxis=dict(range=[0.05, 0.95], showgrid=True, gridcolor="#F1F5F9", zeroline=False, title="Normalized Y", scaleanchor="x", scaleratio=1),
        height=410,
        margin=dict(l=20, r=20, t=45, b=20),
        plot_bgcolor="white",
    )
    return fig


def apply_finger_curl_adjustments(base_landmarks: np.ndarray, curls: dict) -> np.ndarray:
    """Allows users to interactively curl or extend individual fingers in the Landmark Studio."""
    pts = base_landmarks.copy().reshape(21, 3)
    wrist = pts[0]
    for fname, chain in zip(FINGER_NAMES, FINGER_INDICES):
        curl_factor = curls[fname]  # 0.0 = straight/original, 1.0 = fully curled toward palm
        if curl_factor > 0:
            mcp = pts[chain[0]]
            for step, idx in enumerate(chain[1:], start=1):
                target = mcp + np.array([0.0, 0.05 * step, -0.03 * step])
                pts[idx] = (1.0 - curl_factor) * pts[idx] + curl_factor * target
    return pts


def main():
    df, metadata = get_cached_data()

    # Initialize session state for Sentence Builder
    if "sentence_tokens" not in st.session_state:
        st.session_state.sentence_tokens = []

    # Sidebar: Model Configuration & Dataset Stats
    with st.sidebar:
        st.title("🤟 SignSense AI")
        st.caption("Real-Time Hand Landmark & ASL Gesture Classifier")
        st.divider()

        selected_model = st.selectbox(
            "Classification Model",
            options=list(MODEL_REGISTRY.keys()),
            index=0,
            help="Switch between ensemble, kernel, and neural classifiers trained on 78 invariant hand features.",
        )

        pipeline, metrics = get_trained_model(selected_model, len(df))

        col_m1, col_m2 = st.columns(2)
        col_m1.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
        col_m2.metric("Macro F1", f"{metrics['macro_f1'] * 100:.1f}%")

        st.divider()
        st.markdown("**Dataset Summary**")
        st.write(f"- **Gestures Supported:** {len(metadata)} ASL signs")
        st.write(f"- **Total Samples:** {len(df):,} (Train: {metrics['train_samples']}, Test: {metrics['test_samples']})")
        st.write(f"- **Feature Vector:** 78 geometric invariants")
        st.write(f"- **Camera Engine:** {'MediaPipe Ready' if MEDIAPIPE_AVAILABLE else 'Landmark Studio Mode'}")

    # Main Header
    st.title("AI-Based Sign Language Recognition")
    st.markdown(
        "Translate **21-keypoint 3D hand poses** into American Sign Language (ASL) letters and phrases "
        "using geometric feature engineering and open-source machine learning."
    )

    tab_studio, tab_camera, tab_dictionary, tab_analytics = st.tabs([
        "🖐️ Interactive Landmark Studio",
        "📷 Camera / Image Recognition",
        "📖 ASL Gesture Dictionary",
        "📊 Model & Feature Analytics",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: Interactive Landmark Studio & Sentence Builder
    # -------------------------------------------------------------------------
    with tab_studio:
        col_left, col_mid, col_right = st.columns([1.1, 1.3, 1.1], gap="large")

        with col_left:
            st.subheader("1. Pose Input & Articulation")
            sample_gesture = st.selectbox(
                "Load Reference Sign Pose",
                options=sorted(metadata.keys()),
                index=sorted(metadata.keys()).index("I_LOVE_YOU"),
            )
            gesture_subset = df[df["label"] == sample_gesture]
            sample_idx = st.slider("Sample Variation", 0, len(gesture_subset) - 1, 0)
            noise_level = st.slider("Sensor Jitter Simulation", 0.0, 0.03, 0.003, step=0.001)

            with st.expander("Custom Finger Articulation Sliders", expanded=False):
                curls = {}
                for fname in FINGER_NAMES:
                    curls[fname] = st.slider(f"{fname} Curl", 0.0, 1.0, 0.0, step=0.05)

            # Extract base coordinates and apply user perturbations
            coord_cols = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
            raw_row = gesture_subset.iloc[sample_idx][coord_cols].to_numpy(dtype=np.float64).reshape(21, 3)
            rng = np.random.default_rng(seed=sample_idx + int(noise_level * 10000))
            perturbed = raw_row + rng.normal(0, noise_level, size=raw_row.shape)
            active_landmarks = apply_finger_curl_adjustments(perturbed, curls)

        with col_mid:
            st.subheader("2. 21-Keypoint Skeleton")
            fig_skel = plot_hand_skeleton(active_landmarks, title=f"Detected Hand Landmarks ({sample_gesture})")
            st.plotly_chart(fig_skel, use_container_width=True)

        with col_right:
            st.subheader("3. Real-Time Prediction")
            preds = predict_from_landmarks(pipeline, active_landmarks)
            top_pred = preds[0]
            pred_label = top_pred["label"]
            pred_conf = top_pred["confidence"]

            st.success(f"**Predicted Sign:** `{pred_label}` ({pred_conf * 100:.1f}% confidence)")
            st.caption(metadata[pred_label]["description"])

            # Top-5 Probability Bar Chart
            top5_df = pd.DataFrame(preds[:5])
            fig_prob = px.bar(
                top5_df[::-1],
                x="confidence",
                y="label",
                orientation="h",
                text=top5_df[::-1]["confidence"].apply(lambda v: f"{v*100:.1f}%"),
                labels={"confidence": "Probability", "label": "Sign"},
            )
            fig_prob.update_traces(marker_color="#2563EB", textposition="outside")
            fig_prob.update_layout(
                height=230,
                xaxis=dict(range=[0, 1.15], showgrid=False),
                margin=dict(l=10, r=20, t=10, b=10),
                plot_bgcolor="white",
            )
            st.plotly_chart(fig_prob, use_container_width=True)

            # Sentence Builder Controls
            st.markdown("**Sentence Translator Buffer**")
            b1, b2, b3 = st.columns(3)
            if b1.button("➕ Add Sign", use_container_width=True):
                st.session_state.sentence_tokens.append(metadata[pred_label]["spoken_text"])
            if b2.button("␣ Space", use_container_width=True):
                st.session_state.sentence_tokens.append(" ")
            if b3.button("🗑️ Clear", use_container_width=True):
                st.session_state.sentence_tokens = []

            assembled = "".join(st.session_state.sentence_tokens)
            st.text_area(
                "Translated Output",
                value=assembled if assembled else "Click 'Add Sign' to build words or phrases...",
                height=75,
                disabled=True,
            )

    # -------------------------------------------------------------------------
    # TAB 2: Camera / Photo Upload Recognition
    # -------------------------------------------------------------------------
    with tab_camera:
        st.subheader("Live Webcam & Image Inference")
        st.markdown(
            "Capture a hand gesture via your webcam or upload an image (`JPG`/`PNG`). "
            "When `mediapipe` and `opencv-python` are installed, 21 3D hand keypoints are extracted automatically."
        )

        cam_col1, cam_col2 = st.columns([1, 1], gap="large")
        with cam_col1:
            input_mode = st.radio("Input Source", ["Upload Hand Image", "Webcam Snapshot"], horizontal=True)
            img_file = (
                st.file_uploader("Upload a clear hand photo", type=["jpg", "jpeg", "png"])
                if input_mode == "Upload Hand Image"
                else st.camera_input("Take a snapshot of your hand sign")
            )

        with cam_col2:
            if img_file is not None:
                from PIL import Image
                pil_img = Image.open(img_file).convert("RGB")
                img_np = np.array(pil_img)
                st.image(pil_img, caption="Captured Frame", width=320)

                landmarks_cam, status_msg = detect_landmarks_from_image(img_np)
                if landmarks_cam is not None:
                    st.info(status_msg)
                    cam_preds = predict_from_landmarks(pipeline, landmarks_cam)
                    st.success(f"**Recognized Sign:** `{cam_preds[0]['label']}` ({cam_preds[0]['confidence']*100:.1f}%)")
                    st.plotly_chart(plot_hand_skeleton(landmarks_cam, "Extracted Webcam Landmarks"), use_container_width=True)
                else:
                    st.warning(status_msg)
            else:
                st.info("Upload an image or capture a webcam snapshot on the left to run live recognition.")

    # -------------------------------------------------------------------------
    # TAB 3: ASL Gesture Dictionary
    # -------------------------------------------------------------------------
    with tab_dictionary:
        st.subheader("Supported ASL Vocabulary Reference")
        dict_rows = [
            {
                "Sign Label": label,
                "Category": info["category"],
                "Spoken Output": info["spoken_text"],
                "Hand Posture Guide": info["description"],
                "Training Samples": int((df["label"] == label).sum()),
            }
            for label, info in sorted(metadata.items())
        ]
        st.dataframe(pd.DataFrame(dict_rows), use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 4: Model & Feature Analytics
    # -------------------------------------------------------------------------
    with tab_analytics:
        st.subheader(f"Evaluation Diagnostics — {selected_model}")
        cm = metrics["confusion_matrix"]
        classes = metrics["classes"]

        fig_cm = px.imshow(
            cm,
            x=classes,
            y=classes,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted Sign", y="Actual Sign", color="Count"),
        )
        fig_cm.update_layout(title="Validation Confusion Matrix", height=520)
        st.plotly_chart(fig_cm, use_container_width=True)


if __name__ == "__main__":
    main()
