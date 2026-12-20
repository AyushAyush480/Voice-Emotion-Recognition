import librosa
from transformers import AutoFeatureExtractor,Wav2Vec2FeatureExtractor

def load_audio_preprocessor(model_name):
    try:
        return AutoFeatureExtractor.from_pretrained(model_name)
    except Exception:
        return Wav2Vec2FeatureExtractor(
            feature_size=1,
            sampling_rate=16000,
            padding_value=0.0,
            do_normalize=False,
            return_attention_mask=False
        )
def preprocess_audio(file_path,model_name):
    # Load 
    waveform,_ = librosa.load(file_path,sr=16000,mono=True)
    trimmed_waveform,_ = librosa.effects.trim(
        waveform,
        top_db=30
    )
    if len(trimmed_waveform)>8000:
        waveform = trimmed_waveform
    audio_preprocessor = load_audio_preprocessor(model_name)
    model_inputs = audio_preprocessor(waveform,sampling_rate=16000,return_tensors="pt").input_values
    return waveform,model_inputs
