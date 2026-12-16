# Vice-Emotion-Recogniser

This repository implements a speech emotion recognition (SER) pipeline based on a Wav2Vec2 deep learning model. The project is designed for audio preprocessing, model experimentation, and real-time inference through a web interface:

- Audio preprocessing and 16 kHz resampling
- Wav2Vec2-based feature extraction and classification
- Validation evaluation using accuracy and macro F1-score
- Interactive web frontend for uploading and testing sample audio

## Architecture 

The pipeline and application logic are organized across the following modules:

- `notebooks/experimentation.ipynb` — Model training, checkpointing, and evaluation loops
- `backend/model.py` — Wav2Vec2 model loading and inference logic
- `backend/preprocessing.py` — Audio loading, resampling, and tensor formatting
- `backend/main.py` — API endpoints serving emotion predictions
- `frontend/app.py` — User interface for audio input and visualization
- `utils/visualization.py` — Waveform and spectrogram plotting utilities
