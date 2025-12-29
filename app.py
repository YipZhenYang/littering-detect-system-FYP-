from flask import Flask, render_template, Response, request, jsonify
import cv2
import time
import math
import numpy as np
import os
import sqlite3
from datetime import datetime
from ultralytics import YOLO

app = Flask(__name__)

# ======================================================
# 1. DATABASE SETUP (SQLite)
# ======================================================
DB_NAME = "security_system.db"

def init_db():
    """Creates the tables if they don't exist."""
    with sqlite3.connect(DB_NAME) as conn:
        c = conn.cursor()
        # Table 1: Cameras
        c.execute('''CREATE TABLE IF NOT EXISTS cameras 
                     (name TEXT PRIMARY KEY, source TEXT)''')
        # Table 2: Logs (Notifications)
        c.execute('''CREATE TABLE IF NOT EXISTS logs 
                     (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                      timestamp TEXT, 
                      camera TEXT, 
                      status TEXT, 
                      object TEXT)''')
        conn.commit()

        # Add default camera if empty
        c.execute("SELECT count(*) FROM cameras")
        if c.fetchone()[0] == 0:
            c.execute("INSERT INTO cameras (name, source) VALUES (?, ?)", ("Camera 1", "0"))
            conn.commit()

# Initialize DB on startup
init_db()

# ======================================================
# 2. DATABASE HELPER FUNCTIONS
# ======================================================
def get_cameras_from_db():
    with sqlite3.connect(DB_NAME) as conn:
        c = conn.cursor()
        c.execute("SELECT name, source FROM cameras")
        rows = c.fetchall()
        # Convert to dictionary format: {'Name': Source}
        cam_dict = {}
        for name, source in rows:
            # Check if source is an integer (for webcam numbers)
            try:
                cam_dict[name] = int(source)
            except ValueError:
                cam_dict[name] = source
        return cam_dict

def add_camera_to_db(name, source):
    with sqlite3.connect(DB_NAME) as conn:
        try:
            conn.cursor().execute("INSERT INTO cameras (name, source) VALUES (?, ?)", (name, str(source)))
            return True
        except sqlite3.IntegrityError:
            return False # Name already exists

def remove_camera_from_db(name):
    with sqlite3.connect(DB_NAME) as conn:
        conn.cursor().execute("DELETE FROM cameras WHERE name = ?", (name,))

def rename_camera_in_db(old_name, new_name):
    with sqlite3.connect(DB_NAME) as conn:
        try:
            conn.cursor().execute("UPDATE cameras SET name = ? WHERE name = ?", (new_name, old_name))
            return True
        except sqlite3.IntegrityError:
            return False

def add_log_to_db(cam_name, status, obj_name):
    time_str = datetime.now().strftime("%H:%M:%S")
    with sqlite3.connect(DB_NAME) as conn:
        conn.cursor().execute("INSERT INTO logs (timestamp, camera, status, object) VALUES (?, ?, ?, ?)", 
                              (time_str, cam_name, status, obj_name))

def get_logs_from_db():
    with sqlite3.connect(DB_NAME) as conn:
        # Get last 50 logs, ordered by newest first
        c = conn.cursor()
        c.execute("SELECT timestamp, camera, status, object FROM logs ORDER BY id DESC LIMIT 50")
        rows = c.fetchall()
        logs = []
        for r in rows:
            logs.append({
                "time": r[0],
                "camera": r[1],
                "status": r[2],
                "object": r[3]
            })
        return logs

# Load cameras into memory
CAMERAS = get_cameras_from_db()
SYSTEM_ACTIVE = False 

# ======================================================
# 3. AI CONFIGURATION
# ======================================================
MODEL_HUMAN = 'yolov8n.pt'
MODEL_TRASH = 'best.pt'
LITTER_IDS = [0, 2]       
LITTER_TIME_LIMIT = 3.0   
MEMORY_CLEANUP = 5.0      

print("Loading AI Models... Please wait.")
human_model = YOLO(MODEL_HUMAN)
trash_model = YOLO(MODEL_TRASH)
class_names = trash_model.names 

trash_memory = {} 
total_offenses = 0

# ======================================================
# 4. HELPER FUNCTIONS
# ======================================================
def draw_screen(width, height, message, color=(50, 50, 50)):
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    blank[:] = color
    text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
    text_x = (width - text_size[0]) // 2
    text_y = (height + text_size[1]) // 2
    cv2.putText(blank, message, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return blank

def check_overlap(box1, box2):
    if (box1[2] < box2[0] or box1[0] > box2[2] or box1[3] < box2[1] or box1[1] > box2[3]):
        return False
    return True

# ======================================================
# 5. VIDEO LOGIC
# ======================================================
def generate_frames(cam_name):
    global total_offenses, trash_memory, SYSTEM_ACTIVE
    
    # Reload cameras from DB in case they changed
    current_cams = get_cameras_from_db()
    if cam_name not in current_cams: return
    
    source = current_cams.get(cam_name)
    cap = None
    if cam_name not in trash_memory: trash_memory[cam_name] = {}

    while True:
        if not SYSTEM_ACTIVE:
            if cap: cap.release(); cap = None
            frame = draw_screen(640, 360, "STANDBY", (30, 30, 30))
            ret, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.5)
            continue

        if cap is None:
            cap = cv2.VideoCapture(source)
            if isinstance(source, str): cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        success, frame = cap.read()
        if not success:
            frame = draw_screen(640, 360, f"Signal Lost: {cam_name}", (0, 0, 50))
            ret, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            cap.release(); cap = None; time.sleep(2) 
            continue

        frame = cv2.resize(frame, (640, 360)) 
        current_time = time.time()

        # DETECT HUMANS
        human_results = human_model(frame, classes=[0], conf=0.45, verbose=False)
        human_boxes = []
        if len(human_results[0].boxes) > 0:
            human_boxes = human_results[0].boxes.xyxy.cpu().numpy()
            for box in human_boxes:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)

        # TRACK TRASH
        trash_results = trash_model.track(frame, persist=True, conf=0.35, verbose=False, tracker="botsort.yaml")
        local_mem = trash_memory[cam_name]

        if trash_results[0].boxes.id is not None:
            boxes = trash_results[0].boxes.xyxy.cpu().numpy()
            track_ids = trash_results[0].boxes.id.cpu().numpy().astype(int)
            cls_ids = trash_results[0].boxes.cls.cpu().numpy().astype(int)

            for box, t_id, c_id in zip(boxes, track_ids, cls_ids):
                if c_id in LITTER_IDS:
                    obj_name = class_names[c_id]
                    if t_id not in local_mem:
                        local_mem[t_id] = {'start': None, 'state': 'clean', 'label': obj_name}
                    
                    local_mem[t_id]['last_seen'] = current_time
                    local_mem[t_id]['label'] = obj_name

                    # Overlap Check
                    is_held = False
                    for h_box in human_boxes:
                        if check_overlap(box, h_box):
                            is_held = True; break

                    data = local_mem[t_id]
                    color = (0, 255, 0)
                    text = f"{data['label']}: Safe"

                    if is_held:
                        if data['state'] == 'logged':
                             # SAVE TO DB
                             add_log_to_db(cam_name, "CLEANED", data['label'])
                        data['start'] = None
                        data['state'] = 'held'
                    else:
                        if data['start'] is None:
                            data['start'] = current_time
                            data['state'] = 'dropped'
                        
                        elapsed = current_time - data['start']
                        
                        if elapsed > LITTER_TIME_LIMIT:
                            color = (0, 0, 255)
                            text = "LITTER DETECTED!" 
                            if data['state'] != 'logged':
                                total_offenses += 1
                                data['state'] = 'logged'
                                # SAVE TO DB
                                add_log_to_db(cam_name, "LITTERING", data['label'])
                        else:
                            color = (0, 255, 255)
                            text = f"{elapsed:.1f}s"

                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, text, (x1, y1 - 5), 0, 0.6, color, 2)

        cv2.putText(frame, f"{cam_name}", (10, 30), 0, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Offenses: {total_offenses}", (10, 340), 0, 0.7, (0, 0, 255), 2)

        trash_memory[cam_name] = {k:v for k,v in local_mem.items() if current_time - v.get('last_seen', 0) < MEMORY_CLEANUP}

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

# ======================================================
# 6. FLASK ROUTES
# ======================================================
@app.route('/')
def index():
    # Pass current DB cameras to template
    return render_template('index.html', cam_list=get_cameras_from_db())

@app.route('/video_feed/<string:cam_name>')
def video_feed(cam_name):
    return Response(generate_frames(cam_name), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/set_status', methods=['POST'])
def set_status():
    global SYSTEM_ACTIVE
    action = request.json.get('action')
    SYSTEM_ACTIVE = (action == "start")
    return jsonify(success=True)

@app.route('/add_camera', methods=['POST'])
def add_camera():
    data = request.json
    success = add_camera_to_db(data.get('name'), data.get('source'))
    return jsonify(success=success)

@app.route('/rename_camera', methods=['POST'])
def rename_camera():
    data = request.json
    success = rename_camera_in_db(data.get('old_name'), data.get('new_name'))
    return jsonify(success=success)

@app.route('/remove_camera', methods=['POST'])
def remove_camera():
    remove_camera_from_db(request.json.get('name'))
    return jsonify(success=True)

@app.route('/notifications')
def get_notifications():
    # Fetch from DB
    return jsonify(get_logs_from_db())

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)