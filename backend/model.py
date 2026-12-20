import torch 
import torch.nn as nn 
import pickle
import numpy as np
import pandas as pd
from transformers import AutoModel
#with open('emotion_ensemble.pkl','rb') as f:
#  final_ensemble = pickle.load(f)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BACKBONES = {
    "wavlm":"microsoft/wavlm-base-plus",
    "hubert": "facebook/hubert-base-ls960",
    "wav2vec2": "facebook/wav2vec2-base"
}
speech_models = {}
for name,model_name in BACKBONES.items():
    model = AutoModel.from_pretrained(
        model_name,
        output_hidden_states = True
    )
    model.to(device)
    model.eval()
    speech_models[name] = model
def extract_embedding(model_input, backbone):

    model = speech_models[backbone]
    model_input = model_input.to(device)

    with torch.no_grad():

        outputs = model(
            model_input,
            output_hidden_states=True
        )

        hidden_states = outputs.hidden_states

        embeddings = []

        for layer in hidden_states:

            mean = layer.mean(dim=1)
            std = layer.std(dim=1)

            combined = torch.cat([mean, std], dim=1)

            embeddings.append(combined)

        embeddings = torch.stack(embeddings, dim=1)

    return embeddings.cpu().numpy()
NUM_CLASSES = 6

class LayerWeightedMLP(nn.Module):

    def __init__(self, num_layers, features_per_layer,
                 hidden_size=256, input_dropout=0.2, hidden_dropout=0.4):

        super().__init__()

        self.layer_importance = nn.Parameter(torch.zeros(num_layers))

        self.classifier = nn.Sequential(
            nn.Dropout(input_dropout),
            nn.Linear(features_per_layer, hidden_size),
            nn.GELU(),
            nn.Dropout(hidden_dropout),
            nn.Linear(hidden_size, NUM_CLASSES)
        )

    def forward(self, x):

        layer_weights = torch.softmax(self.layer_importance, 0)

        blended = (x * layer_weights[None, :, None]).sum(1)

        return self.classifier(blended)

#______________________________________________#

from pathlib import Path
import pickle

MODEL_PATH = Path(__file__).parent / "emotion_ensemble_raw.pkl"
def load_ensemble():
    import __main__

    __main__.LayerWeightedMLP = LayerWeightedMLP

    with open(MODEL_PATH, "rb") as f:
        ensemble = pickle.load(f)

    return ensemble

#________________________________________________________________________#
BACKBONE_KEYS = {
    "microsoft/wavlm-base-plus": "wavlm",
    "facebook/hubert-base-ls960": "hubert",
    "facebook/wav2vec2-base": "wav2vec2"
}
def predict_emotion(model_inputs, ensemble):

    all_probs = []

    for backbone, components in ensemble.items():

        # Extract raw embeddings
        embeddings = extract_embedding(model_inputs, BACKBONE_KEYS[backbone])

        # Logistic Regression
        layers = components["layers"]
        lr_features = embeddings[:, layers, :].mean(1)

        lr_probs = components["logistic_regression"].predict_proba(
            lr_features
        )

        # MLP predictions
        mlp_probs = []

        for mlp in components["mlp_models"]:

            x = (embeddings - components["feature_mean"]) / components["feature_std"]

            x = torch.tensor(
                x, dtype=torch.float32, device=device
            )

            mlp.eval()

            with torch.no_grad():
                logits = mlp(x)
                probs = torch.softmax(logits, dim=1)

            mlp_probs.append(probs.cpu().numpy())

        avg_mlp_probs = np.mean(mlp_probs, axis=0)

        all_probs.append(lr_probs)
        all_probs.append(avg_mlp_probs)

    # Average all six predictors
    final_probs = np.mean(all_probs, axis=0)

    predicted_class = int(final_probs.argmax(axis=1)[0])

    return predicted_class, final_probs[0]
