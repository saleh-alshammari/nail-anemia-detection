import os
import numpy as np
import cv2
from tqdm import tqdm
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from skimage.feature import graycomatrix, graycoprops

import tensorflow as tf
from tensorflow.keras.applications import (
    EfficientNetB3, EfficientNetB4, ResNet50, DenseNet121
)
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_pre
from tensorflow.keras.applications.resnet import preprocess_input as res_pre
from tensorflow.keras.applications.densenet import preprocess_input as den_pre
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model


DATASET_DIR = r"D:\output"
IMG_SIZE = (300, 300)
TOP_K = 400   


def color_features(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    H, S, V = cv2.split(hsv)

    feats = [
        H.mean(), H.std(), S.mean(), S.std(), V.mean(), V.std(),
        np.percentile(V, 5), np.percentile(V, 95),
        np.percentile(S, 5), np.percentile(S, 95)
    ]
    return feats


def texture_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (128, 128))

    glcm = graycomatrix(
        gray, 
        distances=[1], 
        angles=[0], 
        levels=256, 
        symmetric=True, 
        normed=True
    )

    props = [
        graycoprops(glcm, 'contrast')[0, 0],
        graycoprops(glcm, 'dissimilarity')[0, 0],
        graycoprops(glcm, 'homogeneity')[0, 0],
        graycoprops(glcm, 'energy')[0, 0],
        graycoprops(glcm, 'correlation')[0, 0],
        graycoprops(glcm, 'ASM')[0, 0],
    ]
    return props

MODELS = {
    "EfficientNetB3": (EfficientNetB3(weights="imagenet", include_top=False, pooling="avg"), eff_pre),
    "EfficientNetB4": (EfficientNetB4(weights="imagenet", include_top=False, pooling="avg"), eff_pre),
    "ResNet50":       (ResNet50(weights="imagenet", include_top=False, pooling="avg"), res_pre),
    "DenseNet121":    (DenseNet121(weights="imagenet", include_top=False, pooling="avg"), den_pre),
}


def extract_features(model_name):
    print(f"extracting: {model_name}")

    base_model, preprocess_fn = MODELS[model_name]
    model = Model(inputs=base_model.input, outputs=base_model.output)

    X, y = [], []

    for label, folder in enumerate(["normal", "Anmeic"]):
        folder_path = os.path.join(DATASET_DIR, folder)
        print(f"\n Processing folder: {folder}")

        for file_name in tqdm(os.listdir(folder_path)):
            img_path = os.path.join(folder_path, file_name)

            try:
                img = image.load_img(img_path, target_size=IMG_SIZE)
                img_arr = image.img_to_array(img)
                img_arr_exp = np.expand_dims(img_arr, axis=0)
                img_pre = preprocess_fn(img_arr_exp)

                deep_feat = model.predict(img_pre, verbose=0).flatten()

                img_rgb = cv2.cvtColor(img_arr.astype(np.uint8), cv2.COLOR_BGR2RGB)
                color_feat = color_features(img_rgb)
                texture_feat = texture_features(img_rgb)

                full_feat = np.concatenate([deep_feat, color_feat, texture_feat])

                X.append(full_feat)
                y.append(label)

            except Exception as e:
                print("Skipping:", e)
                continue

    X = np.array(X)
    y = np.array(y)

    np.save(f"{model_name}_X.npy", X)
    np.save(f"{model_name}_y.npy", y)

    print(f"\n DONE → Saved {model_name}_X.npy & {model_name}_y.npy")
    return X, y


def clean_and_select(X, y, model_name):
    print("\n Cleaning and selecting best features")

    var = X.var(axis=0)
    valid = var > 1e-6
    X = X[:, valid]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    mi = mutual_info_classif(X_scaled, y)
    idx = np.argsort(mi)[::-1][:TOP_K]

    X_best = X_scaled[:, idx]

    np.save(f"StrongFeatures_{model_name}_X.npy", X_best)
    np.save(f"StrongFeatures_{model_name}_y.npy", y)

    print(f"Saved StrongFeatures_{model_name}_X.npy  → shape = {X_best.shape}")
    return X_best


print("\n starting FULL Processing for ALL CNN Models\n")

for cnn in MODELS.keys():
    X, y = extract_features(cnn)
    clean_and_select(X, y, cnn)