# Speech Emotion Recognition using CNN-LSTM

## Project Overview

This project focuses on recognizing human emotions from speech audio using a Deep Learning model built with a Convolutional Neural Network (CNN) and Long Short-Term Memory (LSTM).

The model uses audio signal processing techniques to extract meaningful features from speech and classify recordings into eight different emotional categories.

## Technologies Used

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Scikit-learn

## Dataset

This project uses the **Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)**.

The speech dataset contains recordings from 24 professional actors, covering eight emotional categories:

1. Neutral
2. Calm
3. Happy
4. Sad
5. Angry
6. Fearful
7. Disgust
8. Surprised

The dataset is not included in this repository. Download it separately and place the extracted `Audio_Speech_Actors_01-24` folder in the project directory.

**Dataset attribution:** RAVDESS by Livingstone and Russo (2018). Dataset licence: CC BY-NC-SA 4.0. Please follow the dataset licence and attribution requirements.

## Model Architecture

The project uses a CNN-LSTM architecture.

- **MFCC:** Extracts important spectral characteristics from audio.
- **Delta MFCC:** Captures changes in MFCC features over time.
- **Delta-Delta MFCC:** Captures the rate of change of Delta features.
- **CNN:** Learns local patterns from the extracted audio features.
- **LSTM:** Learns temporal relationships in speech.
- **Dense + Softmax:** Classifies the input into one of eight emotions.

A total of 120 features are extracted for each audio recording by combining MFCC, Delta and Delta-Delta features.

## Data Preprocessing

1. Load audio recordings using Librosa.
2. Extract 40 MFCC coefficients.
3. Calculate Delta and Delta-Delta features.
4. Combine the three feature sets.
5. Apply zero-padding to obtain consistent sequence lengths.
6. Normalize features using training-set statistics.
7. Split the dataset by actor to evaluate performance on unseen speakers.

### Dataset Split

| Dataset | Actors | Recordings |
|---|---:|---:|
| Training | 16 | 960 |
| Validation | 4 | 240 |
| Testing | 4 | 240 |

## Current Model Performance

The current experimental version achieved:

| Metric | Result |
|---|---:|
| Test Accuracy | 13.33% |

**Note:** This is an initial experimental result, not the final performance of the project. Model accuracy and generalization are still being investigated and improved.

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd Speech-Emotion-Recognition
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download and extract the RAVDESS speech dataset into the project directory.

Run the model:

```bash
python CNN_LSTM.py
```

## Future Improvements

- Improve feature extraction and preprocessing.
- Experiment with audio data augmentation.
- Improve CNN-LSTM architecture and hyperparameters.
- Evaluate performance using precision, recall and F1-score.
- Improve generalization to unseen speakers.
- Deploy the trained model as a REST API.

## Project Status

**In Progress** – Initial CNN-LSTM implementation completed. Model optimization and performance improvement are ongoing.

## Author

Aravind