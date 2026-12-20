import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import base64


st.set_page_config(
    page_title="Voice Emotion Recognition",
    page_icon="🎙️",
    layout="wide"
)

API_URL = "http://13.200.222.196:8000/predict"

EMOTIONS = [
    "Neutral",
    "Happy",
    "Sad",
    "Angry",
    "Fearful",
    "Surprised"
]


st.markdown(
    """
    <style>
        .main-title {
            text-align: center;
            font-size: 40px;
            font-weight: bold;
            margin-bottom: 5px;
        }

        .subtitle {
            text-align: center;
            color: gray;
            font-size: 17px;
            margin-bottom: 30px;
        }

        .prediction-card {
            padding: 25px;
            border-radius: 12px;
            background-color: #202B3C;
            text-align: center;
            color: white;
            margin-bottom: 15px;
        }

        .prediction-card h2 {
            font-size: 30px;
            margin-bottom: 5px;
        }
    </style>
    """,
    unsafe_allow_html=True
)


st.markdown(
    '<div class="main-title">🎙️ Voice Emotion Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Upload a voice recording and discover the emotion behind it.</div>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("📁 Upload Audio")

uploaded_file = st.file_uploader(
    "Choose an audio file",
    type=["wav"]
)



if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button("Analyze Voice", type="primary"):

        with st.spinner("Analyzing your voice..."):

            try:

                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        "audio/wav"
                    )
                }

                response = requests.post(
                    API_URL,
                    files=files,
                    timeout=300
                )

                response.raise_for_status()

                result = response.json()
                predicted_emotion = result["predicted_emotion"]
                confidence = result["confidence"]
                probabilities = result["probabilities"]
                spectrogram = result["mel_spectrogram"]

                st.success("Analysis completed successfully!")

                st.divider()
                st.subheader("📊 Prediction Results")

                col1, col2 = st.columns(2)

                with col1: 

                    st.markdown(
                        f"""
                            <div class="prediction-card">
                            <h3>Predicted Emotion</h3>
                            <h2>{predicted_emotion}</h2>
                            </div>
                            """,
                        unsafe_allow_html=True
                    )

                with col2:

                    st.markdown(
                        f"""
                            <div class="prediction-card">
                            <h3>Confidence Score</h3>
                            <h2>{confidence * 100:.2f}%</h2>
                            </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.divider()
                st.subheader("📈 Emotion Confidence Distribution")

                df = pd.DataFrame(
                    {
                        "Emotion": list(probabilities.keys()),
                        "Confidence": [
                            value * 100
                            for value in probabilities.values()
                        ]
                    }
                )

                df["Emotion"] = pd.Categorical(
                    df["Emotion"],
                    categories=EMOTIONS,
                    ordered=True
                )

                df = df.sort_values("Emotion")

                fig = px.bar(
                    df,
                    x="Emotion",
                    y="Confidence",
                    text="Confidence",
                    labels={
                        "Confidence": "Confidence (%)",
                        "Emotion": "Emotion"
                    },
                    range_y=[0, 110]
                )

                fig.update_traces(
                    texttemplate="%{text:.2f}%",
                    textposition="outside"
                )

                fig.update_layout(
                    showlegend=False,
                    yaxis_title="Confidence (%)",
                    xaxis_title="Emotion"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.divider()

                st.subheader("🎵 Mel Spectrogram")

                image_bytes = base64.b64decode(spectrogram)

                st.image(
                    image_bytes,
                    caption="Mel Spectrogram of Uploaded Audio",
                    use_container_width=True
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to FastAPI. "
                    "Please start your backend server."
                )

            except requests.exceptions.Timeout:
                st.error(
                    "Prediction took too long. Please try again."
                )

            except requests.exceptions.RequestException as e:
                st.error(f"API Error: {e}")

            except Exception as e:
                st.error(f"Something went wrong: {e}")

else:
    st.info("Please upload a WAV audio file to get started.")




st.divider()

st.markdown(
    """
    <div style="text-align: center; color: gray;">
        Voice Emotion Recognition | Powered by Deep Learning
    </div>
    """,
    unsafe_allow_html=True
)
