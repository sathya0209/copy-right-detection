from flask import Flask, render_template, request, redirect, send_from_directory, url_for, Response
import os
import cv2
import numpy as np
import soundfile as sf
import time
import re
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from moviepy.editor import VideoFileClip, AudioFileClip

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
TEMP_FOLDER = "temp"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(TEMP_FOLDER, exist_ok=True)

# Load YOLO model
model = YOLO("yolov8n.pt")

# ---------------- HOME ----------------
@app.route('/')
def index():
    return render_template("index.html")

# ---------------- LOGIN ----------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        return redirect('/dashboard')
    return render_template("login.html")

# ---------------- REGISTER ----------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        return redirect('/login')
    return render_template("register.html")

# ---------------- DASHBOARD ----------------
@app.route('/dashboard')
def dashboard():
    return render_template("dashboard.html")

# ---------------- YOLO DETECTION ----------------
def clamp_box(box, width, height):
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width - 1))
    y2 = max(0, min(int(y2), height - 1))
    if x2 <= x1:
        x2 = min(width - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(height - 1, y1 + 1)
    return (x1, y1, x2, y2)


def expand_box(box, width, height, pad_ratio=0.12):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    pad_w = int(w * pad_ratio)
    pad_h = int(h * pad_ratio)
    return clamp_box((x1 - pad_w, y1 - pad_h, x2 + pad_w, y2 + pad_h), width, height)


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / float(area_a + area_b - inter + 1e-9)


def detect_logo(frame, conf_thres=0.25):
    results = model(frame)[0]
    boxes = []
    frame_h, frame_w = frame.shape[:2]

    # If a custom logo model is used, class names often include logo/brand/text/label.
    keyword_classes = {"logo", "brand", "text", "label", "sign"}

    for box in results.boxes:
        conf = float(box.conf[0]) if box.conf is not None else 0.0
        if conf < conf_thres:
            continue

        cls_id = int(box.cls[0]) if box.cls is not None else -1
        cls_name = str(results.names.get(cls_id, "")).lower() if hasattr(results, 'names') else ""

        # For generic models, keep detections if confidence is strong.
        # For custom models, prioritize classes related to logos/brands/text.
        if cls_name and any(k in cls_name for k in keyword_classes):
            keep = True
        else:
            keep = conf >= 0.45

        if not keep:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        expanded = expand_box((x1, y1, x2, y2), frame_w, frame_h, pad_ratio=0.15)
        boxes.append(expanded)

    return boxes


def detect_text_regions(frame):
    # Lightweight text-region detector to catch moving brand names.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    connected = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_h, frame_w = frame.shape[:2]
    boxes = []

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area < 400 or h < 10 or w < 25:
            continue
        aspect = w / float(h + 1e-6)
        if aspect < 1.2 or aspect > 20:
            continue
        boxes.append(expand_box((x, y, x + w, y + h), frame_w, frame_h, pad_ratio=0.2))

    return boxes


def merge_boxes(boxes, iou_threshold=0.35):
    merged = []
    for box in boxes:
        has_merged = False
        for i, m in enumerate(merged):
            if box_iou(box, m) >= iou_threshold:
                x1 = min(box[0], m[0])
                y1 = min(box[1], m[1])
                x2 = max(box[2], m[2])
                y2 = max(box[3], m[3])
                merged[i] = (x1, y1, x2, y2)
                has_merged = True
                break
        if not has_merged:
            merged.append(box)
    return merged

def blur_logo(frame, boxes):
    for (x1, y1, x2, y2) in boxes:
        roi = frame[y1:y2, x1:x2]
        if roi.size > 0:
            # Strong blur + pixelation for better privacy on moving logos/text.
            small = cv2.resize(roi, (max(8, (x2 - x1) // 12), max(8, (y2 - y1) // 12)), interpolation=cv2.INTER_LINEAR)
            pixelated = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
            blurred = cv2.GaussianBlur(pixelated, (51, 51), 0)
            frame[y1:y2, x1:x2] = blurred
    return frame

# ---------------- AUDIO PROCESS ----------------
def extract_audio(video_path, audio_path):
    clip = VideoFileClip(video_path)
    clip.audio.write_audiofile(audio_path)

def detect_music(audio_path):
    try:
        import librosa
    except ModuleNotFoundError as e:
        if 'pkg_resources' in str(e) or 'pkg_resources' in getattr(e, 'name', ''):
            raise ModuleNotFoundError(
                "Missing dependency 'pkg_resources' required by librosa.\n"
                "Install setuptools in your environment: `pip install -U setuptools`"
            ) from e
        raise

    y, sr = librosa.load(audio_path)

    energy = np.array([
        np.sum(y[i:i+1000]**2)
        for i in range(0, len(y), 1000)
    ])

    threshold = np.mean(energy)

    timestamps = []
    for i, e in enumerate(energy):
        if e > threshold:
            timestamps.append(i)

    return timestamps, y, sr

def mute_audio(y, sr, timestamps, output_path):
    for t in timestamps:
        start = t * 1000
        end = start + 2000
        y[start:end] = 0

    sf.write(output_path, y, sr)

# ---------------- MERGE ----------------
def merge_audio_video(video_path, audio_path, output_path):
    video = VideoFileClip(video_path)
    audio = AudioFileClip(audio_path)

    final = video.set_audio(audio)
    final.write_videofile(output_path)

    return output_path

# ---------------- FULL PIPELINE ----------------
def process_video(input_video, final_output=None):

    temp_audio = os.path.join(TEMP_FOLDER, "audio.wav")
    clean_audio = os.path.join(TEMP_FOLDER, "clean_audio.wav")
    temp_video = os.path.join(TEMP_FOLDER, "video.mp4")
    if final_output is None:
        final_output = os.path.join(OUTPUT_FOLDER, "final_output.mp4")

    # 1. Extract audio
    extract_audio(input_video, temp_audio)

    # 2. Detect music
    timestamps_audio, y, sr = detect_music(temp_audio)

    # 3. Mute audio
    mute_audio(y, sr, timestamps_audio, clean_audio)

    # 4. Process video frames
    cap = cv2.VideoCapture(input_video)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(3))
    height = int(cap.get(4))

    out = cv2.VideoWriter(temp_video,
                          cv2.VideoWriter_fourcc(*'mp4v'),
                          fps,
                          (width, height))

    frame_count = 0
    logo_timestamps = []
    tracked_boxes = []
    track_hold_frames = 8
    max_tracks = 30

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        logo_boxes = detect_logo(frame)
        text_boxes = detect_text_regions(frame)
        detected_boxes = merge_boxes(logo_boxes + text_boxes, iou_threshold=0.3)

        # Motion-aware persistence: keep blur boxes alive for a few frames
        # even if one frame misses a detection.
        for t in tracked_boxes:
            t['ttl'] -= 1

        for d in detected_boxes:
            best_idx = -1
            best_iou = 0.0
            for i, t in enumerate(tracked_boxes):
                iou = box_iou(d, t['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i

            if best_idx >= 0 and best_iou >= 0.2:
                prev = tracked_boxes[best_idx]['box']
                px = (prev[0] + prev[2]) / 2.0
                py = (prev[1] + prev[3]) / 2.0
                dx = (d[0] + d[2]) / 2.0
                dy = (d[1] + d[3]) / 2.0
                tracked_boxes[best_idx]['vx'] = dx - px
                tracked_boxes[best_idx]['vy'] = dy - py
                tracked_boxes[best_idx]['box'] = d
                tracked_boxes[best_idx]['ttl'] = track_hold_frames
            else:
                tracked_boxes.append({'box': d, 'ttl': track_hold_frames, 'vx': 0.0, 'vy': 0.0})

        frame_h, frame_w = frame.shape[:2]
        next_tracks = []
        boxes_to_blur = []
        for t in tracked_boxes:
            if t['ttl'] <= 0:
                continue
            b = t['box']
            predicted = clamp_box(
                (b[0] + t['vx'], b[1] + t['vy'], b[2] + t['vx'], b[3] + t['vy']),
                frame_w,
                frame_h
            )
            t['box'] = predicted
            boxes_to_blur.append(predicted)
            next_tracks.append(t)

        tracked_boxes = next_tracks[:max_tracks]
        boxes_to_blur = merge_boxes(boxes_to_blur, iou_threshold=0.4)

        if boxes_to_blur:
            logo_timestamps.append(frame_count)
            frame = blur_logo(frame, boxes_to_blur)

        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()

    # 5. Merge
    merge_audio_video(temp_video, clean_audio, final_output)

    return final_output, logo_timestamps, timestamps_audio

# ---------------- UPLOAD ----------------
@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['video']
    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    # create a unique output filename so multiple uploads don't overwrite
    name, _ = os.path.splitext(filename)
    out_fname = f"{name}_{int(time.time())}.mp4"
    out_path = os.path.join(OUTPUT_FOLDER, out_fname)

    output, logo_ts, audio_ts = process_video(path, final_output=out_path)

    all_ts = ["Frame " + str(t) for t in logo_ts] + ["Audio seg " + str(t) for t in audio_ts]

    video_url = url_for('output_video', filename=out_fname)

    return render_template("result.html",
                           video_path=video_url,
                           timestamps=all_ts)


@app.route('/outputs/<path:filename>')
def output_video(filename):
    # Support HTTP Range requests for efficient video streaming in browsers
    file_path = os.path.join(OUTPUT_FOLDER, filename)
    if not os.path.exists(file_path):
        return "Not found", 404

    file_size = os.path.getsize(file_path)
    range_header = request.headers.get('Range', None)
    if not range_header:
        return send_from_directory(OUTPUT_FOLDER, filename, mimetype='video/mp4')

    # Parse the Range header
    m = re.match(r'bytes=(\d+)-(\d*)', range_header)
    if m:
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else file_size - 1
    else:
        start = 0
        end = file_size - 1

    if end >= file_size:
        end = file_size - 1

    length = end - start + 1

    with open(file_path, 'rb') as f:
        f.seek(start)
        data = f.read(length)

    rv = Response(data, 206, mimetype='video/mp4', direct_passthrough=True)
    rv.headers.add('Content-Range', f'bytes {start}-{end}/{file_size}')
    rv.headers.add('Accept-Ranges', 'bytes')
    rv.headers.add('Content-Length', str(length))
    return rv

# ---------------- RUN ----------------
if __name__ == "__main__":
    # Disable the reloader to avoid repeated restarts caused by
    # changes detected in site-packages or other watched files.
    app.run(debug=True, use_reloader=False)