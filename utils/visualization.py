import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import io
import base64


def generate_mel_spectrogram(waveform, sr=16000):

    # Convert audio into Mel Spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_mels=128
    )

    # Convert power spectrogram into decibels
    mel_spec_db = librosa.power_to_db(
        mel_spec,
        ref=np.max
    )

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 4))

    img = librosa.display.specshow(
        mel_spec_db,
        sr=sr,
        x_axis="time",
        y_axis="mel",
        ax=ax
    )

    ax.set_title("Mel Spectrogram")

    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()

    # Save image in memory
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)

    buffer.seek(0)

    # Convert image into Base64 string
    image_base64 = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return image_base64
