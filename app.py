import os
import re
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import mysql.connector
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
CORS(app)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "AI MODEL", "models", "spam_model.joblib")
VEC_PATH = os.path.join(PROJECT_ROOT, "AI MODEL", "models", "tfidf_vectorizer.joblib")
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "Frontend")

MYSQL_HOST = "localhost"
MYSQL_USER = "root"
MYSQL_PASSWORDS = ["student123", "Student123", ""]
MYSQL_DB = "sms_spam_db"

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)


def get_db_connection():
    last_err = None
    for pwd in MYSQL_PASSWORDS:
        try:
            return mysql.connector.connect(
                host=MYSQL_HOST,
                user=MYSQL_USER,
                password=pwd,
                database=MYSQL_DB,
                use_pure=True,
                connection_timeout=5,
            )
        except mysql.connector.Error as err:
            last_err = err
    raise last_err

def clean_sms_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def save_prediction_to_mysql(sms_text, label, spam_prob, confidence, user_id):
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT model_id FROM model_versions WHERE is_active = TRUE ORDER BY model_id DESC LIMIT 1")
        row = cursor.fetchone()
        if not row:
            cursor.execute("SELECT model_id FROM model_versions ORDER BY model_id DESC LIMIT 1")
            row = cursor.fetchone()
        model_id = row[0] if row else 1

        valid_user_id = None
        if user_id is not None and str(user_id).isdigit():
            uid = int(user_id)
            cursor.execute("SELECT user_id FROM users WHERE user_id = %s", (uid,))
            if cursor.fetchone():
                valid_user_id = uid

        cursor.execute(
            "INSERT INTO messages (user_id, sms_text, char_count) VALUES (%s, %s, %s)",
            (valid_user_id, sms_text, len(sms_text)),
        )
        message_id = cursor.lastrowid

        cursor.execute(
            """
            INSERT INTO predictions (message_id, model_id, predicted_label, spam_probability, confidence_level)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (message_id, model_id, label, round(spam_prob, 4), confidence),
        )
        prediction_id = cursor.lastrowid
        conn.commit()
        return prediction_id, message_id, None
    except Exception as exc:
        return None, None, str(exc)
    finally:
        if conn and conn.is_connected():
            conn.close()


@app.route("/", methods=["GET"])
def serve_home():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/api/predict", methods=["POST"])
def predict_sms():
    data = request.get_json(silent=True) or {}
    sms_text = (data.get("sms_text") or "").strip()
    user_id = data.get("user_id")

    if not sms_text:
        return jsonify({"error": "Please enter an SMS message first."}), 400

    cleaned = clean_sms_text(sms_text)
    if not cleaned:
        return jsonify({"error": "Please enter letters/words in the SMS text."}), 400

    vec = vectorizer.transform([cleaned])
    pred_class = int(model.predict(vec)[0])
    probs = model.predict_proba(vec)[0]
    spam_prob = float(probs[1])
    ham_prob = float(probs[0])

    label = "Spam" if pred_class == 1 else "Ham"
    active_prob = spam_prob if label == "Spam" else ham_prob
    confidence = "High" if active_prob >= 0.85 else ("Medium" if active_prob >= 0.60 else "Low")

    pred_id, msg_id, db_err = save_prediction_to_mysql(sms_text, label, spam_prob, confidence, user_id)

    return jsonify({
        "prediction_id": pred_id or "Not saved (check MySQL)",
        "message_id": msg_id,
        "prediction": label,
        "spam_probability": round(spam_prob * 100, 2),
        "ham_probability": round(ham_prob * 100, 2),
        "confidence_level": confidence,
        "db_warning": db_err,
        "disclaimer": "AI prediction is an estimate based on historical SMS data, not a guarantee of safety.",
    }), 200


@app.route("/api/history", methods=["GET"])
def get_history():
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM vw_scan_history ORDER BY prediction_id DESC LIMIT 50")
        rows = cursor.fetchall()
        for r in rows:
            if r.get("predicted_at") is not None:
                r["predicted_at"] = str(r["predicted_at"])
        return jsonify({"history": rows}), 200
    except Exception as exc:
        return jsonify({"history": [], "error": str(exc)}), 200
    finally:
        if conn and conn.is_connected():
            conn.close()


@app.route("/api/dashboard", methods=["GET"])
def dashboard_stats():
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute("SELECT COUNT(*) AS total_scans FROM predictions")
        total_scans = cursor.fetchone()["total_scans"]

        cursor.execute("SELECT COUNT(*) AS spam_count FROM predictions WHERE predicted_label = 'Spam'")
        spam_count = cursor.fetchone()["spam_count"]

        cursor.execute("SELECT COUNT(*) AS ham_count FROM predictions WHERE predicted_label = 'Ham'")
        ham_count = cursor.fetchone()["ham_count"]

        cursor.execute("SELECT COUNT(*) AS total_feedback FROM feedback")
        total_feedback = cursor.fetchone()["total_feedback"]

        cursor.execute(
            """
            SELECT model_name, algorithm, accuracy, spam_precision, spam_recall, spam_f1_score
            FROM model_versions WHERE is_active = TRUE ORDER BY model_id DESC LIMIT 1
            """
        )
        active_model = cursor.fetchone()

        return jsonify({
            "total_scans": total_scans,
            "spam_count": spam_count,
            "ham_count": ham_count,
            "total_feedback": total_feedback,
            "active_model": active_model,
        }), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        if conn and conn.is_connected():
            conn.close()


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    data = request.get_json(silent=True) or {}
    prediction_id = data.get("prediction_id")
    is_correct = data.get("is_correct")
    actual_label = data.get("actual_label")
    comments = (data.get("comments") or "").strip() or None
    user_id = data.get("user_id")

    if prediction_id is None or str(prediction_id).isdigit() is False:
        return jsonify({"error": "Valid numeric Prediction ID is required."}), 400

    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        valid_user_id = int(user_id) if (user_id is not None and str(user_id).isdigit()) else None
        cursor.execute(
            """
            INSERT INTO feedback (prediction_id, user_id, is_correct, actual_label, comments)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (int(prediction_id), valid_user_id, 1 if bool(is_correct) else 0, actual_label or None, comments),
        )
        conn.commit()
        return jsonify({"message": "Feedback saved to MySQL.", "feedback_id": cursor.lastrowid}), 201
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        if conn and conn.is_connected():
            conn.close()


@app.route("/api/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}
    full_name = (data.get("full_name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not full_name or not email or len(password) < 6:
        return jsonify({"error": "Name, email, and password (min 6 chars) are required."}), 400

    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT user_id FROM users WHERE email = %s", (email,))
        if cursor.fetchone():
            return jsonify({"error": "Email already registered."}), 409

        cursor.execute(
            "INSERT INTO users (full_name, email, password_hash, role) VALUES (%s, %s, %s, 'student')",
            (full_name, email, generate_password_hash(password)),
        )
        conn.commit()
        return jsonify({"message": "Registered successfully.", "user_id": cursor.lastrowid, "full_name": full_name}), 201
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        if conn and conn.is_connected():
            conn.close()


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not email or not password:
        return jsonify({"error": "Email and password are required."}), 400

    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT user_id, full_name, email, password_hash, role FROM users WHERE email = %s", (email,))
        user = cursor.fetchone()
        if not user or not check_password_hash(user["password_hash"], password):
            return jsonify({"error": "Invalid email or password."}), 401

        return jsonify({
            "message": "Login successful.",
            "user": {
                "user_id": user["user_id"],
                "full_name": user["full_name"],
                "email": user["email"],
                "role": user["role"],
            },
        }), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        if conn and conn.is_connected():
            conn.close()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)