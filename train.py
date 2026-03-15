import argparse, json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np
import tensorflow as tf
from data_utils import load_and_restore_labels
from model_build import build_model

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Data.npz")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out-dir", default=".")
    a = p.parse_args()
    if not os.path.isfile(a.data): raise FileNotFoundError(a.data)
    tx, ty, vx, vy, names, nc = load_and_restore_labels(os.path.abspath(a.data))
    print("Train:", tx.shape[0], "Valid:", vx.shape[0], "Classes:", nc)
    model = build_model(nc, tx.shape[1], tx.shape[2])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    hist = model.fit(tx, ty, validation_data=(vx, vy), epochs=a.epochs, batch_size=a.batch_size, verbose=1)
    out = os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)
    model.save(os.path.join(out, "model.h5"))
    json.dump({"epochs": list(range(1, len(hist.history["accuracy"])+1)), "accuracy": [float(x) for x in hist.history["accuracy"]], "loss": [float(x) for x in hist.history["loss"]], "val_accuracy": [float(x) for x in hist.history["val_accuracy"]], "val_loss": [float(x) for x in hist.history["val_loss"]]}, open(os.path.join(out, "training_log.json"), "w", encoding="utf-8"), indent=2)
    json.dump({"class_names": names, "n_classes": nc}, open(os.path.join(out, "model_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    u, c = np.unique(ty, return_counts=True)
    json.dump({int(uu): int(cc) for uu, cc in zip(u, c)}, open(os.path.join(out, "train_class_counts.json"), "w", encoding="utf-8"), indent=2)
    uv, cv = np.unique(vy, return_counts=True)
    idx = np.argsort(cv)[-5:][::-1]
    json.dump([{"class_id": int(uv[i]), "class_name": names[uv[i]], "count": int(cv[i])} for i in idx], open(os.path.join(out, "valid_top5_classes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("Done.")
    return 0

if __name__ == "__main__": exit(main())
