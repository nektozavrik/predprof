import json
import os
import numpy as np
from flask import Flask, request, redirect, url_for, session, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from functools import wraps

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "users.db")
SECRET_KEY = os.environ.get("SECRET_KEY", "secret")
MODEL_PATH = os.path.join(BASE, "model.h5")
META_PATH = os.path.join(BASE, "model_meta.json")
LOG_PATH = os.path.join(BASE, "training_log.json")
COUNTS_PATH = os.path.join(BASE, "train_class_counts.json")
TOP5_PATH = os.path.join(BASE, "valid_top5_classes.json")
UPLOAD_DIR = os.path.join(BASE, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

import db
db.DATABASE = DB_PATH

app = Flask(__name__, static_folder="static", static_url_path="")
app.secret_key = SECRET_KEY
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

_model = None
_meta = None

def get_model():
    global _model, _meta
    if _model is None and os.path.isfile(MODEL_PATH):
        try:
            import tensorflow as tf
            _model = tf.keras.models.load_model(MODEL_PATH)
            _meta = json.load(open(META_PATH, "r", encoding="utf-8")) if os.path.isfile(META_PATH) else {}
        except Exception:
            pass
    return _model, _meta

def login_required(f):
    @wraps(f)
    def w(*a, **k):
        if not session.get("user"): return redirect(url_for("login_page"))
        return f(*a, **k)
    return w

def admin_required(f):
    @wraps(f)
    def w(*a, **k):
        if not session.get("user") or session.get("user", {}).get("role") != "admin": return redirect(url_for("dashboard"))
        return f(*a, **k)
    return w

@app.route("/")
def index():
    return redirect(url_for("dashboard") if session.get("user") else url_for("login_page"))

@app.route("/login", methods=["GET", "POST"])
def login_page():
    if request.method == "POST":
        u = db.check_user(request.form.get("login", "").strip(), request.form.get("password", ""))
        if u: session["user"] = u; return redirect(url_for("dashboard"))
        return redirect(url_for("login_page") + "?error=1")
    return send_from_directory("static", "login.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login_page"))

@app.route("/dashboard")
@login_required
def dashboard():
    return send_from_directory("static", "dashboard.html")

@app.route("/admin")
@admin_required
def admin_page():
    return send_from_directory("static", "admin.html")

@app.route("/api/user")
@login_required
def api_user():
    return jsonify(session["user"])

@app.route("/api/admin/users", methods=["GET"])
@admin_required
def api_list_users():
    return jsonify(db.get_all_users())

@app.route("/api/admin/users", methods=["POST"])
@admin_required
def api_create_user():
    d = request.get_json() or request.form
    login, password = (d.get("login") or "").strip(), d.get("password") or ""
    name, surname = (d.get("name") or "").strip(), (d.get("surname") or "").strip()
    if not name or not surname: return jsonify({"ok": False, "error": "Имя и фамилия"}), 400
    if not login or not password: return jsonify({"ok": False, "error": "Логин и пароль"}), 400
    if not db.create_user(login, password, name, surname):
        return jsonify({"ok": False, "error": "Логин занят"}), 400
    return jsonify({"ok": True})

@app.route("/api/analytics/training_log")
@login_required
def api_training_log():
    if not os.path.isfile(LOG_PATH): return jsonify({"epochs": [], "val_accuracy": [], "val_loss": []})
    d = json.load(open(LOG_PATH, "r", encoding="utf-8"))
    return jsonify({"epochs": d.get("epochs", []), "val_accuracy": d.get("val_accuracy", []), "val_loss": d.get("val_loss", [])})

@app.route("/api/analytics/train_class_counts")
@login_required
def api_train_class_counts():
    if not os.path.isfile(COUNTS_PATH): return jsonify({"labels": [], "counts": []})
    c = json.load(open(COUNTS_PATH, "r", encoding="utf-8"))
    items = sorted(c.items(), key=lambda x: (x[1], x[0]), reverse=True)[:30]
    return jsonify({"labels": [f"Класс {k}" for k, _ in items], "counts": [v for _, v in items]})

@app.route("/api/analytics/valid_top5")
@login_required
def api_valid_top5():
    if not os.path.isfile(TOP5_PATH): return jsonify({"labels": [], "counts": []})
    d = json.load(open(TOP5_PATH, "r", encoding="utf-8"))
    return jsonify({"labels": [x.get("class_name", str(x.get("class_id"))) for x in d], "counts": [x.get("count", 0) for x in d]})

@app.route("/api/analytics/test_accuracy")
@login_required
def api_test_accuracy():
    p = os.path.join(UPLOAD_DIR, "last_eval.json")
    if not os.path.isfile(p): return jsonify({"labels": [], "correct": []})
    d = json.load(open(p, "r", encoding="utf-8"))
    return jsonify({"labels": d.get("labels", []), "correct": d.get("correct", [])})

def evaluate_test_npz(path):
    model, meta = get_model()
    if model is None: return None, "Модель не загружена"
    from data_utils import load_test_npz
    names = meta.get("class_names", [])
    lid = {n: i for i, n in enumerate(names)}
    try: tx, ty, _ = load_test_npz(path, label_to_id=lid)
    except Exception as e: return None, str(e)
    mask = ty >= 0
    if not np.any(mask): return None, "Нет записей"
    tx, ty = tx[mask], ty[mask]
    loss, acc = model.evaluate(tx, ty, verbose=0)
    pred = np.argmax(model.predict(tx, verbose=0), axis=1)
    correct = (pred == ty).astype(int).tolist()
    json.dump({"labels": [f"Запись {i+1}" for i in range(len(correct))], "correct": correct}, open(os.path.join(UPLOAD_DIR, "last_eval.json"), "w", encoding="utf-8"))
    return {"loss": float(loss), "accuracy": float(acc), "n_samples": len(ty)}, None

@app.route("/api/upload_test", methods=["POST"])
@login_required
def api_upload_test():
    if "file" not in request.files: return jsonify({"ok": False, "error": "Нет файла"}), 400
    f = request.files["file"]
    if not f.filename or not f.filename.lower().endswith(".npz"): return jsonify({"ok": False, "error": "Нужен .npz"}), 400
    path = os.path.join(UPLOAD_DIR, secure_filename(f.filename) or "test.npz")
    f.save(path)
    r, err = evaluate_test_npz(path)
    if r is None: return jsonify({"ok": False, "error": err}), 400
    return jsonify({"ok": True, "loss": r["loss"], "accuracy": r["accuracy"], "n_samples": r["n_samples"]})

if __name__ == "__main__":
    db.init_db()
    app.run(host="0.0.0.0", port=5000, debug=True)
