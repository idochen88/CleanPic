import sys
import os
import uuid

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

# מוסיף את תיקיית src ל-path כדי שנוכל לייבא את pipeline
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# משנה את תיקיית העבודה לשורש הפרויקט כדי ש-pipeline ימצא את קבצי ה-pth
os.chdir(os.path.join(os.path.dirname(__file__), '..'))

from pipeline import run_pipeline

app = Flask(__name__, static_folder=os.path.join(os.path.dirname(__file__), '..', 'frontend'))
CORS(app)

@app.route('/')
def index():
    return app.send_static_file('index.html')


UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route('/upload', methods=['POST'])
def upload():
    """מקבל תמונה, שומר אותה, מחזיר את מידותיה"""
    if 'image' not in request.files:
        return jsonify({'error': 'לא נשלחה תמונה'}), 400

    file = request.files['image']

    # שמירת הקובץ עם שם ייחודי — ממיר הכל ל-jpg דרך PIL כדי לתמוך ב-webp וסוגים אחרים
    from PIL import Image as PILImage
    unique_id = uuid.uuid4().hex
    filepath = os.path.join(UPLOAD_FOLDER, f"{unique_id}.jpg")
    img_pil = PILImage.open(file).convert("RGB")
    img_pil.save(filepath, "JPEG")
    filename = f"{unique_id}.jpg"

    # קריאת מידות התמונה
    import cv2
    img = cv2.imread(filepath)
    h, w = img.shape[:2]

    return jsonify({
        'filename': filename,
        'width': w,
        'height': h
    })


@app.route('/process', methods=['POST'])
def process():
    """מקבל שם קובץ + bbox, מריץ pipeline, מחזיר תמונה מעובדת"""
    data = request.get_json()

    filename = data.get('filename')
    x1 = int(data.get('x1'))
    y1 = int(data.get('y1'))
    x2 = int(data.get('x2'))
    y2 = int(data.get('y2'))

    img_path = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(img_path):
        return jsonify({'error': 'קובץ לא נמצא'}), 404

    # שם ייחודי לתוצאה — נתיב מוחלט
    result_filename = f"result_{uuid.uuid4().hex}.jpg"
    project_root = os.path.join(os.path.dirname(__file__), '..')
    result_path = os.path.abspath(os.path.join(project_root, 'data', 'output', result_filename))

    run_pipeline(img_path, x1, y1, x2, y2, output_path=result_path)

    return send_file(result_path, mimetype='image/jpeg')


if __name__ == '__main__':
    app.run(debug=True, port=5000)
