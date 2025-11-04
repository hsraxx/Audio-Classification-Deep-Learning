import librosa, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from django.conf import settings

# Defer heavy imports / model loading until first request to avoid slow startup
assets_dir = settings.ASSETS_ROOT
warnings.filterwarnings("ignore")

# load small resources now (pickle for labels) but keep model loading lazy
final = pd.read_pickle(assets_dir + "extracted_df.pkl")
y = np.array(final["class"].tolist())
le = LabelEncoder()
le.fit_transform(y)

# model placeholders — will be loaded on demand
Model1_ANN = None
Model2_CNN1D = None
Model3_CNN2D = None


def _load_models_if_needed():
    """Load ML models into module globals on first use."""
    global Model1_ANN, Model2_CNN1D, Model3_CNN2D
    # import tensorflow lazily to avoid slow startup when Django imports views
    from tensorflow.keras.models import load_model
    if Model1_ANN is None:
        Model1_ANN = load_model(assets_dir + "Model1.h5")
    if Model2_CNN1D is None:
        Model2_CNN1D = load_model(assets_dir + "Model2.h5")
    if Model3_CNN2D is None:
        Model3_CNN2D = load_model(assets_dir + "Model3.h5")


def extract_feature(audio_path):
    audio_data, sample_rate = librosa.load(audio_path, res_type="kaiser_fast")
    feature = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=128)
    feature_scaled = np.mean(feature.T, axis=0)
    return np.array([feature_scaled])


def ANN_print_prediction(audio_path):
    _load_models_if_needed()
    prediction_feature = extract_feature(audio_path)
    predicted_vector = np.argmax(Model1_ANN.predict(prediction_feature), axis=-1)
    predicted_class = le.inverse_transform(predicted_vector)
    return predicted_class[0]


def CNN1D_print_prediction(audio_path):
    _load_models_if_needed()
    tmp = extract_feature(audio_path)
    prediction_feature = np.expand_dims(tmp, axis=2)
    predicted_vector = np.argmax(Model2_CNN1D.predict(prediction_feature), axis=-1)
    predicted_class = le.inverse_transform(predicted_vector)
    return predicted_class[0]


def CNN2D_print_prediction(audio_path):
    _load_models_if_needed()
    tmp2 = extract_feature(audio_path)
    prediction_feature = tmp2.reshape(tmp2.shape[0], 16, 8, 1)
    predicted_vector = np.argmax(Model3_CNN2D.predict(prediction_feature), axis=-1)
    predicted_class = le.inverse_transform(predicted_vector)
    return predicted_class[0]
