# Voice Emotion Recognition for New Speakers

This project listens to a short voice clip and predicts one of six emotions: **neutral, happy, sad, angry, fearful or surprised**. The aim is to do this well for people the model has never heard before.

## How I started

My first approach was to fine-tune the initial layers of a pretrained speech model and keep changing the parameter values to improve the result.

This had two problems:

- **It took a lot of time.** Every change meant training again.
- **I was only getting 67% accuracy on the test data.**

The training score was about 97%, so the model looked like it was learning well. In reality it was learning **each actor's way of speaking, not the emotions**. When it heard a new voice, much of what it had learned no longer applied.

## How I solved it

I searched for a better way and changed the approach:

1. **Keep the speech models frozen.** WavLM, HuBERT and Wav2Vec2 are used only to turn audio into numbers (embeddings). Their weights are never changed.
2. **Remove each speaker's voice signature.** Each speaker's features are normalised using that speaker's own average and spread, so what remains is mostly how the voice changes with emotion.
3. **Train only small classifiers.** For each speech model there is a logistic regression and a small neural network (MLP). Their predictions are averaged into an ensemble.
4. **Test on unseen actors.** An actor is either in training or in testing, never both.

### How much speaker normalisation helped

Best single-layer accuracy on unseen development actors:

| Speech model | Without | With |
|---|---|---|
| WavLM base-plus | 77.2% | 85.0% |
| HuBERT base | 74.2% | 82.5% |
| Wav2Vec2 base | 77.3% | 86.1% |

## Results

| Evaluation | Accuracy | Macro-F1 |
|---|---|---|
| **6-round cross-validation over all 24 actors** | **90.8% ± 1.3%** | **0.908** |
| 5-fold cross-validation on 20 development actors | 87.5% | 0.876 |
| 4 locked-away test actors | 95.5% | 0.951 |

The **90.8%** figure is the fairest one to quote, because every actor is unseen exactly once. The 95.5% comes from only four actors, who may be easier than average. The 90.8% may still be slightly optimistic, because the layers were chosen using 20 of the same actors.

The first attempt and this version may not have been tested on the same split, so treat the improvement from 67% as approximate.

## Real-world use

**Problem:** in a voice call, *how* something is said often matters as much as *what* is said, and nobody can listen closely to every call.

**Where this could help:**

- **Customer support centres:** flag calls where a caller sounds increasingly angry, so a supervisor can step in or review them first.
- **Voice assistants and phone menus:** hand over to a human when a user sounds frustrated.
- **Call-quality review:** pick out which recordings are worth listening to, instead of sampling at random.
- **Language and public-speaking practice:** give learners feedback on whether their tone matches what they intended.

In a support centre, for example, the system would collect a few clips from a caller, compare later clips against them, and raise a flag for a person to check. It should assist that person, not make decisions alone.

**What is needed before real use:**

- Training and testing on natural speech. RAVDESS is acted, and real emotions are subtler.
- Testing with background noise, phone-quality audio, other languages and accents.
- A way to normalise a new speaker. The current method uses several clips from the same person, including the clips being predicted, and was tested on speakers who had a mix of emotions. A single clip, or a caller who is angry throughout, may give much worse results.
- Consent from the people whose voices are analysed.
- Data that permits commercial use. RAVDESS is released under a non-commercial licence (CC BY-NC-SA 4.0).

This is a learning project and is not suitable for medical, hiring or legal decisions.

## Dataset

[RAVDESS](https://zenodo.org/records/1188976): 24 actors, two sentences. This project uses 1,056 speech clips across six emotions (calm and disgust are left out).

## How to run

1. Install the libraries:

   ```bash
   pip install numpy pandas matplotlib librosa torch transformers scikit-learn tqdm
   ```

2. Download the RAVDESS speech audio and extract it, keeping one folder per actor.
3. In `experimentation.ipynb`, set `AUDIO_FOLDER` and `EMBEDDING_CACHE_FOLDER` to your own paths.
4. Run the cells from top to bottom. Creating embeddings takes about 5 minutes per speech model on a CPU, and they are cached for later runs.

The last cell saves the models, trained on the 20 development actors, to `saved_model/emotion_ensemble.pkl`. To load this file, the `LayerWeightedMLP` class must be defined first. New audio also needs the same embedding and speaker-normalisation steps. Only open pickle files you trust.

## Limitations and next steps

- Only 24 voices, two sentences and one language.
- Not yet tested on a different dataset.
- Next: train on more speakers (CREMA-D, TESS, EMO-DB), try `wavlm-large`, and test on a completely separate dataset.
