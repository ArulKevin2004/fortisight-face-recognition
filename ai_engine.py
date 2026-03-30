import os
import json
import time
import redis
import numpy as np
import cv2
from datetime import datetime

from database import SessionLocal
from face_recognition_engine import FaceRecognitionEngine

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

def main():
    print("Starting Central Face Recognition Engine...")
    
    # Load AI
    # We pass None initially or just let it not load if we want to be clean, 
    # but the engine needs a session to load the initial faces.
    # So we'll use a short-lived session here.
    with SessionLocal() as db:
        engine = FaceRecognitionEngine(db_session=db)
    
    # Connect to Redis
    r = redis.from_url(REDIS_URL)
    print("Connected to Redis successfully. Waiting for frames...")
    
    while True:
        # Blocking pop from the queue (waits indefinitely until a frame arrives)
        # format: (queue_name, packet_bytes)
        result = r.brpop("frame_queue", timeout=0)
        
        if result:
            queue_name, packet = result
            
            # Start a fresh database session to avoid stale caches
            with SessionLocal() as db:
                try:
                    # Check if it's a JSON command without a SPLIT
                    if b"|SPLIT|" not in packet:
                        msg = json.loads(packet.decode('utf-8'))
                        if msg.get("command") == "reload_faiss":
                            print("Received command to reload FAISS index.")
                            engine.reload_model(db)
                        continue

                    # Split metadata from image bytes
                    parts = packet.split(b"|SPLIT|", 1)
                    if len(parts) != 2:
                        continue
                        
                    metadata_bytes, img_bytes = parts
                    metadata = json.loads(metadata_bytes.decode('utf-8'))

                    cam_name = metadata.get("cam_name")
                    timestamp = metadata.get("timestamp")
                    
                    # Decode the JPEG back to a numpy array frame
                    nparr = np.frombuffer(img_bytes, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    
                    if frame is None:
                        continue
                    
                    # RUN THE HEAVY AI
                    faces = engine.app.get(frame)
                    
                    recognized_users = []
                    for face in faces:
                        embedding = face.normed_embedding
                        user, distance = engine.identify_face(db, embedding)
                        
                        if user:
                            recognized_users.append({
                                "id": user.id,
                                "name": user.name,
                                "distance": float(distance),
                                "is_blacklisted": user.is_blacklisted
                            })
                        else:
                            recognized_users.append(None)
                    
                    if any(u is not None for u in recognized_users):
                        names_seen = [u['name'] for u in recognized_users if u]
                        
                        # 1. Print locally for debugging
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] Camera '{cam_name}' saw: {names_seen}")
                        
                        # 2. Broadcast to the NestJS cluster via Redis Pub/Sub for WebSockets
                        event_payload = {
                            "event": "face_recognized",
                            "camera": cam_name,
                            "timestamp": datetime.now().isoformat(),
                            "users": [u for u in recognized_users if u]
                        }
                        r.publish("detection_events", json.dumps(event_payload))

                    # --- SAVE DETECTIONS TO REDIS ---
                    current_detections = []
                    for i, face in enumerate(faces):
                        bbox = face.bbox.astype(int)
                        x1, y1, x2, y2 = bbox
                        
                        # Match with recognized user if possible
                        name = "Unknown"
                        is_blacklisted = False
                        if i < len(recognized_users) and recognized_users[i]:
                            name = recognized_users[i]["name"]
                            is_blacklisted = recognized_users[i]["is_blacklisted"]
                        
                        current_detections.append({
                            "bbox": [int(x1), int(y1), int(x2), int(y2)],
                            "name": name,
                            "is_blacklisted": is_blacklisted
                        })

                    # Save lightweight JSON to Redis for main.py to render instantly
                    r.setex(f"latest_detections:{cam_name}", 5, json.dumps(current_detections))

                except Exception as e:
                    print(f"Error processing frame: {e}")

if __name__ == "__main__":
    time.sleep(2)  # Wait for DB/Redis to start
    main()
