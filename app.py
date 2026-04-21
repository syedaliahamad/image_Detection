from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from ultralytics import YOLO
from werkzeug.utils import secure_filename
import os
import cv2

app = Flask(__name__)
CORS(app)

# Load model
model = YOLO("yolov8n.pt")

# Folders
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ✅ NEW: Serve index.html from Flask directly
@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Allowed: png, jpg, jpeg, webp, bmp"}), 400

    filename = secure_filename(file.filename)
    upload_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(upload_path)

    results = model(upload_path)

    detections = []
    output_filename = None

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            name = model.names[cls]
            conf = float(box.conf[0])
            detections.append({
                "name": name,
                "confidence": round(conf * 100, 2)
            })

        output_filename = f"output_{filename}"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)
        annotated_frame = r.plot()
        cv2.imwrite(output_path, annotated_frame)

    if output_filename is None:
        return jsonify({"error": "Detection failed, no results returned"}), 500

    return jsonify({
        "detections": detections,
        "output_image": output_filename
    })


@app.route("/outputs/<filename>")
def get_output(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)


if __name__ == "__main__":
    app.run(debug=True)