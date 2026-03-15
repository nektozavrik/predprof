from tensorflow import keras
from tensorflow.keras import layers

def build_model(n_classes, input_length=80000, input_channels=1):
    return keras.Sequential([
        layers.Input(shape=(input_length, input_channels)),
        layers.Conv1D(32, 25, activation="relu", strides=2),
        layers.MaxPooling1D(4),
        layers.Conv1D(64, 15, activation="relu", strides=2),
        layers.MaxPooling1D(4),
        layers.Conv1D(128, 5, activation="relu"),
        layers.GlobalMaxPooling1D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(n_classes, activation="softmax"),
    ])
