"""Breast cancer image classifier on BreakHis (400X), tested only on patients it has never seen.

Fixes compared with the first version:
  1. split by patient, so photos of one patient are never in both training and testing
  2. images are prepared with VGG16's own preprocess_input
  3. the last convolution block of VGG16 is fine-tuned, not only the new layers on top
  4. small head (global average pooling) instead of 13 million extra weights
  5. Adam with a sensible learning rate
  6. the edge of the feature map is cut off, so the model must look at tissue and not at the image border

Every image is tested exactly once, by a model that did not see its patient (5-fold cross-validation).
Run:  python train.py --data path/to/classificacao_binaria/400X
"""
import argparse
import gc
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras
from keras import layers
from keras.applications import VGG16
from keras.applications.vgg16 import preprocess_input

SIZE, SEED, CLASSES = 224, 42, ["benign", "malignant"]


def patient_of(name):
    """SOB_B_A-14-22549AB-400-001.png -> 14-22549AB"""
    return re.match(r"SOB_[BM]_[A-Z]+-(\d+-\w+)-\d+-", name).group(1)


def load(folder):
    x, y, who = [], [], []
    for label, name in enumerate(CLASSES):
        for f in sorted((Path(folder) / name).glob("*.png")):
            x.append(np.asarray(Image.open(f).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8))
            y.append(label)
            who.append(patient_of(f.name))
    return np.stack(x), np.array(y), np.array(who)


class Batches(keras.utils.PyDataset):
    """Training batches. Tissue has no up or down, so flips and quarter turns are safe; stain colour varies, so colour is jittered."""

    def __init__(self, x, y, rows, size=16, seed=SEED):
        super().__init__()
        self.x, self.y, self.rows, self.size, self.rng = x, y, rows, size, np.random.default_rng(seed)
        self.order = self.rng.permutation(rows)

    def __len__(self):
        return int(np.ceil(len(self.rows) / self.size))

    def __getitem__(self, i):
        ids = self.order[i * self.size:(i + 1) * self.size]
        out = np.empty((len(ids), SIZE, SIZE, 3), dtype="float32")
        for j, k in enumerate(ids):
            im = np.rot90(self.x[k], self.rng.integers(4))
            if self.rng.random() < 0.5:
                im = im[:, ::-1]
            gain, shift = self.rng.uniform(0.9, 1.1, 3).astype("float32"), np.float32(self.rng.uniform(-12, 12))
            out[j] = np.clip(im * gain + shift, 0, 255)
        return preprocess_input(out), self.y[ids].astype("float32")

    def on_epoch_end(self):
        self.order = self.rng.permutation(self.rows)


def build():
    base = VGG16(weights="imagenet", include_top=False, input_shape=(SIZE, SIZE, 3))
    for layer in base.layers:
        layer.trainable = layer.name.startswith("block5")
    # VGG16 pads every image with zeros. Left alone, the model learned to read that empty border instead of the tissue:
    # half of the Grad-CAM heat sat on the top edge, even with the photo upside down. So the border cells are cut off.
    x = layers.Cropping2D(2)(base.get_layer("block5_conv3").output)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    return keras.Model(base.input, layers.Dense(1, activation="sigmoid")(x))


def predict(model, x, rows):
    """Average over each image and its mirror image, in small batches to save memory."""
    out = []
    for i in range(0, len(rows), 16):
        b = x[rows[i:i + 16]]
        a = [np.asarray(keras.ops.convert_to_numpy(model(preprocess_input(v.astype("float32")), training=False))).ravel() for v in (b, b[:, :, ::-1])]
        out.append((a[0] + a[1]) / 2)
    return np.concatenate(out)


def fit(x, y, rows, epochs, seed):
    keras.utils.set_random_seed(seed)
    model = build()
    steps = int(np.ceil(len(rows) / 16))
    rate = keras.optimizers.schedules.CosineDecay(5e-5, steps * epochs)
    model.compile(optimizer=keras.optimizers.Adam(rate), loss="binary_crossentropy")
    weight = len(rows) / (2 * np.bincount(y[rows]))
    model.fit(Batches(x, y, rows, seed=seed), epochs=epochs, class_weight={0: weight[0], 1: weight[1]}, verbose=0)
    return model


def scores(y, p, who):
    ids = np.unique(who)
    py, pp = np.array([y[who == i][0] for i in ids]), np.array([p[who == i].mean() for i in ids])
    tn, fp, fn, tp = confusion_matrix(y, p > 0.5).ravel()
    return {
        "images": len(y), "patients": len(ids),
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "accuracy": accuracy_score(y, p > 0.5), "balanced_accuracy": balanced_accuracy_score(y, p > 0.5),
        "malignant_found": tp / (tp + fn), "benign_right": tn / (tn + fp),
        "always_malignant_accuracy": float(np.mean(y)),
        "patient_roc_auc": roc_auc_score(py, pp), "patient_accuracy": accuracy_score(py, pp > 0.5),
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def plots(y, p, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, red = "#2B5BFF", "#FF4F1F"
    fig, ax = plt.subplots(figsize=(6, 6)); f, t, _ = roc_curve(y, p)
    ax.plot(f, t, color=blue, lw=2.5, label=f"ROC AUC = {roc_auc_score(y, p):.2f}"); ax.plot([0, 1], [0, 1], "k--", label="guessing = 0.50")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve, unseen patients"); ax.legend(); fig.tight_layout(); fig.savefig(out / "roc_curve.png", dpi=160)
    fig, ax = plt.subplots(figsize=(6, 6)); a, b, _ = precision_recall_curve(y, p)
    ax.plot(b, a, color=red, lw=2.5, label=f"PR AUC = {average_precision_score(y, p):.2f}"); ax.axhline(y.mean(), color="k", ls="--", label=f"guessing = {y.mean():.2f}")
    ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02), title="Precision and recall, unseen patients"); ax.legend(); fig.tight_layout(); fig.savefig(out / "precision_recall_curve.png", dpi=160)
    fig, ax = plt.subplots(figsize=(8, 4)); bins = np.linspace(0, 1, 26)
    ax.hist(p[y == 0], bins, color=blue, alpha=.6, label="Benign"); ax.hist(p[y == 1], bins, color=red, alpha=.6, label="Malignant")
    ax.set(xlabel="Predicted probability of malignant", ylabel="Images", title="Predictions, unseen patients"); ax.legend(); fig.tight_layout(); fig.savefig(out / "probability_distribution.png", dpi=160)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="dataset_cancer_v1/classificacao_binaria/400X")
    a.add_argument("--epochs", type=int, default=12)
    a.add_argument("--folds", type=int, default=5)
    a.add_argument("--out", default=".")
    a.add_argument("--save-folds", action="store_true", help="keep the model of every fold")
    a.add_argument("--save-model", action="store_true", help="also train on every image and save the model for the app")
    o = a.parse_args()
    out = Path(o.out); out.mkdir(exist_ok=True)
    x, y, who = load(o.data)
    print(len(y), "images,", len(np.unique(who)), "patients", flush=True)
    p, per_fold = np.zeros(len(y)), []
    for k, (tr, te) in enumerate(StratifiedGroupKFold(o.folds, shuffle=True, random_state=SEED).split(x, y, who)):
        assert not set(who[tr]) & set(who[te])  # no patient on both sides
        model = fit(x, y, tr, o.epochs, SEED + k)
        p[te] = predict(model, x, te)
        per_fold.append(roc_auc_score(y[te], p[te]))
        print(f"fold {k + 1}: {len(np.unique(who[te]))} unseen patients, ROC AUC {per_fold[-1]:.3f}", flush=True)
        if o.save_folds:
            model.save(out / f"fold{k + 1}.keras")
        del model
        keras.backend.clear_session()
        gc.collect()
    r = scores(y, p, who); r["roc_auc_per_fold"] = per_fold; r["epochs"] = o.epochs
    (out / "results.json").write_text(json.dumps(r, indent=2))
    np.save(out / "predictions.npy", p)
    plots(y, p, out)
    print(json.dumps(r, indent=2))
    if o.save_model:
        fit(x, y, np.arange(len(y)), o.epochs, SEED).save(out / "breast_cancer_vgg16.keras")


if __name__ == "__main__":
    main()
