
import librosa
from pathlib import Path
import numpy as np 
from tensorflow.keras.callbacks import (EarlyStopping , ReduceLROnPlateau , ModelCheckpoint)
from tensorflow.keras.regularizers import l2
import tensorflow as tf 
from tensorflow.keras.models import Model
from tensorflow.keras.layers import ( Input , Conv1D , MaxPooling1D , LSTM , Dense , Dropout,BatchNormalization,Bidirectional , GlobalAveragePooling1D,GlobalMaxPooling1D,Concatenate)
from sklearn.utils.class_weight import compute_class_weight


def normalize_features(X_data, sequence_lengths, mean, std):

    normalized = np.zeros_like(X_data, dtype=np.float32)

    for i in range(len(X_data)):

        length = sequence_lengths[i]

        normalized[i, :, :length] = (
            X_data[i, :, :length] - mean
        ) / std

    return normalized


dataset_path = Path(__file__).resolve().parent
audio_dataset_path = dataset_path / "Audio_Speech_Actors_01-24"

actor_folders = sorted(audio_dataset_path.glob("Actor_*"))
audio_files = sorted(audio_dataset_path.rglob("*.wav"))

print("Audios Dataset Path:",audio_dataset_path)
print("Total actors:", len(actor_folders))
print("Total audio files:", len(audio_files))

emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

all_mfcc = []
all_labels = []
all_actor_id = []
all_lengths =[]

for audio_path in audio_files:

    audio, sample_rate = librosa.load(audio_path, sr=22050)
    trimmed , _ = librosa.effects.trim(audio , top_db=25)
    if len(trimmed) >= 4608:
        audio = trimmed

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc , order = 2 )
    combined_features = np.concatenate( [mfcc , delta , delta2],axis=0)
    
    emotion_code = audio_path.stem.split("-")[2]
    emotion = emotion_map[emotion_code]
    actor_id = audio_path.parent.name 

    all_mfcc.append(combined_features)
    all_labels.append(emotion) 
    all_actor_id.append(actor_id)
    all_lengths.append(combined_features.shape[1])

print("\nTotal MFCC matrices:", len(all_mfcc))
print("Total emotion labels:", len(all_labels))

print("\nFirst audio:", audio_files[0].name)
print("First emotion:", all_labels[0])


max_frames = max(all_lengths)
print("Maximum time frames after trimming:",max_frames)

lengths = np.array(all_lengths)
X = []

for mfcc in all_mfcc:
    if mfcc.shape[1] < max_frames:
        padding = max_frames - mfcc.shape[1]

        mfcc = np.pad(mfcc ,((0,0),(0,padding)),mode="constant")
    X.append(mfcc)

X = np.array(X , dtype= np.float32)
print("Final X Shape:",X.shape)

label_to_id = {
    "neutral": 0,
    "calm": 1,
    "happy": 2,
    "sad": 3,
    "angry": 4,
    "fearful": 5,
    "disgust": 6,
    "surprised": 7
}

y = np.array([label_to_id[label] for label in all_labels])
print("Y shape:", y.shape)
print("Lets 30 labels are:", y[20:50])


actor_ids = np.array(all_actor_id)

unique_actors = sorted(set(actor_ids))
print("Unique Actors:",len(unique_actors))

rng = np.random.default_rng(42)
rng.shuffle(unique_actors)

train_actors = unique_actors[:16]
val_actors = unique_actors[16:20]
test_actors = unique_actors[20:24]

train_indices = np.where(np.isin(actor_ids , train_actors))[0]
val_indices = np.where(np.isin(actor_ids , val_actors))[0]
test_indices = np.where(np.isin(actor_ids , test_actors))[0]

X_train , y_train = X[train_indices] , y[train_indices]
X_val , y_val = X[val_indices], y[val_indices]
X_test , y_test = X[test_indices],y[test_indices]

train_lengths = lengths[train_indices]
val_lengths = lengths[val_indices]
test_lengths = lengths[test_indices]

train_valid_frames = np.concatenate([ 
    X_train[i, :, :train_lengths[i]]
    for i in range(len(X_train))
], axis=1)

mean = np.mean(train_valid_frames,axis=1, keepdims=True)
std = np.std(train_valid_frames,axis=1,keepdims=True)
std = np.maximum(std, 1e-8)

X_train = normalize_features(X_train, train_lengths, mean, std)
X_val = normalize_features(X_val, val_lengths, mean, std)
X_test = normalize_features(X_test, test_lengths, mean, std)

print("\nDataset split")
print("Training:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Testing:", X_test.shape, y_test.shape)

print("Training actors:", train_actors)
print("Validation actors:", val_actors)
print("Testing actors:", test_actors)

X_train = np.transpose(X_train,(0,2,1))
X_val = np.transpose(X_val , (0,2,1))
X_test = np.transpose(X_test , (0,2,1))

print("Training input shape:", X_train.shape)
print("Validation input shape:", X_val.shape)
print("Testing input shape:", X_test.shape)

#Model 
inputs = Input(shape=(X_train.shape[1], X_train.shape[2]))

x = Conv1D(64, 5, padding="same", activation="relu", kernel_regularizer=l2(1e-4))(inputs)
x = BatchNormalization()(x)
x = MaxPooling1D(2)(x)
x = Dropout(0.25)(x)

x = Conv1D(128, 3, padding="same", activation="relu", kernel_regularizer=l2(1e-4))(x)
x = BatchNormalization()(x)
x = MaxPooling1D(2)(x)
x = Dropout(0.25)(x)

x = Bidirectional(LSTM(64, return_sequences=True, dropout=0.2))(x)

# Combine average tone and peak emotional bursts across time
avg_pool = GlobalAveragePooling1D()(x)
max_pool = GlobalMaxPooling1D()(x)
x = Concatenate()([avg_pool, max_pool])

x = Dense(64, activation="relu", kernel_regularizer=l2(1e-4))(x)
x = Dropout(0.4)(x)
outputs = Dense(8, activation="softmax")(x)

model = Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-5,
        verbose=1
    ),
    ModelCheckpoint(
        "best_voice_emotion.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]

classes = np.unique(y_train)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=32,
    callbacks=callbacks,
    class_weight=class_weights
)

test_loss, test_accuracy = model.evaluate(X_test, y_test)
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)