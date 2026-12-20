import tempfile
import os
from fastapi import FastAPI,Path,HTTPException,Query,UploadFile,File
from fastapi.responses import JSONResponse
from utils.visualization import generate_mel_spectrogram
from preprocessing import preprocess_audio
from model import load_ensemble,predict_emotion
emotion_labels = ["Neutral","Happy","Sad","Angry","Fearful","Surprised"]
app = FastAPI()
ensemble = load_ensemble()
@app.get('/home')
def Home():
    return {'Message':'Model to predict the emotion of a voice'}

@app.post('/predict')
async def predict(file: UploadFile = File(...)):

    # Save uploaded audio temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp:
        temp.write(await file.read())
        temp_path = temp.name

    try:
        
        model_name = "microsoft/wavlm-base-plus"

        waveform, model_inputs = preprocess_audio(
            temp_path,
            model_name
        )

        predicted_class, probabilities = predict_emotion(
            model_inputs,
            ensemble
        )

        spectrogram = generate_mel_spectrogram(waveform)

        return {
            "predicted_emotion": emotion_labels[predicted_class],
            "confidence": float(probabilities[predicted_class]),
            "probabilities": {
                emotion_labels[i]: float(probabilities[i])
                for i in range(len(emotion_labels))
            },

            "mel_spectrogram": spectrogram
        }


    finally:
        os.remove(temp_path)
