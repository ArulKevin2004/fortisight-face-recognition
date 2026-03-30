import os
import shutil
import cv2
import numpy as np
import asyncio
from pathlib import Path
from typing import List
from fastapi import FastAPI, Depends, File, UploadFile, Form, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import time
import json
from sqlalchemy.orm import Session
from pydantic import BaseModel

from database import SessionLocal, engine, Base, User
from face_recognition_engine import FaceRecognitionEngine
from video_processor import VideoProcessor
import redis

# Ensure models are created
Base.metadata.create_all(bind=engine)

app = FastAPI(title="Face Recognition API")

# Allow the React frontend (port 5173) and NestJS proxy (port 3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directory where uploaded video files are stored
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Dependency to get DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Initialize the global Face Engine (loads FAISS index on startup)
# We do this once so it doesn't reload for every request.
# Caution: In production, you might want to manage the DB session differently for initialization
init_db_session = SessionLocal()
face_engine = FaceRecognitionEngine(db_session=init_db_session)
init_db_session.close()

# Global Queue for WebSockets
ws_queue = asyncio.Queue()
connected_clients: List[WebSocket] = []
latest_frames = {}
active_processors = {}

# Global Redis Connection
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
redis_client = redis.from_url(REDIS_URL)

class ProcessStreamRequest(BaseModel):
    cam_name: str
    source: str

# Blacklist entry via image upload replaces BlacklistRequest

@app.post("/api/upload_video")
async def upload_video(file: UploadFile = File(...)):
    """Upload a video file for offline inference.
    Returns the relative path so either host or docker containers can resolve it correctly.
    """
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
    suffix = Path(file.filename or "upload").suffix.lower()
    if suffix not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{suffix}'. Allowed: {allowed_extensions}")

    dest = UPLOAD_DIR / file.filename
    # If a file with the same name already exists, make it unique
    if dest.exists():
        stem = Path(file.filename).stem
        dest = UPLOAD_DIR / f"{stem}_{int(time.time())}{suffix}"

    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Return the relative path from the project root (e.g., 'uploads/filename.mp4')
    relative_path = f"uploads/{dest.name}"
    return {"path": relative_path, "filename": dest.name}


@app.post("/api/register")
async def register_user(
    name: str = Form(...), 
    image: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    if not image:
        raise HTTPException(status_code=400, detail="No image uploaded.")
        
    contents = await image.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise HTTPException(status_code=400, detail=f"Could not read image file {image.filename}")
        
    embedding, error = face_engine.get_embeddingsFromImage(img)
    if error:
        raise HTTPException(status_code=400, detail=f"Image {image.filename}: {error}")
        
    embeddings_list = [embedding]
        
    # Process and save the embeddings
    try:
        user = face_engine.register_user(db, name, embeddings_list)
        # Inform AI engine to reload FAISS
        redis_client.lpush("frame_queue", json.dumps({"command": "reload_faiss"}).encode('utf-8'))
        return {"message": "User registered successfully", "user_id": user.id, "name": user.name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/process_camera")
async def process_camera(request: ProcessStreamRequest):
    """Signals the distributed camera worker to start capturing."""
    redis_client.set(f"camera_active:{request.cam_name}", "true")
    # Clean up old raw frames just in case
    redis_client.delete(f"latest_raw_frame:{request.cam_name}")
    redis_client.delete(f"latest_detections:{request.cam_name}")
    return {"message": f"Camera {request.cam_name} activated"}

@app.post("/api/stop_camera/{cam_name}")
async def stop_camera(cam_name: str):
    """Signals the distributed camera worker to pause capturing."""
    redis_client.set(f"camera_active:{cam_name}", "false")
    return {"message": f"Stop signal sent to camera {cam_name}"}

def generate_frames(cam_name: str):
    DELAY_FRAMES = int(os.environ.get("VIDEO_DELAY_FRAMES", "7"))  # ~200ms delay at 30-35fps
    
    while True:
        # Get delayed frame from Redis rolling buffer to sync with AI processing latency
        frame_bytes = None
        current_id_bytes = redis_client.get(f"frame_counter:{cam_name}")
        
        if current_id_bytes:
            current_id = int(current_id_bytes)
            target_id = max(1, current_id - DELAY_FRAMES)
            frame_bytes = redis_client.get(f"frame:{cam_name}:{target_id}")
            
        # Fallback if buffer is empty or target_id expired
        if not frame_bytes:
            frame_bytes = redis_client.get(f"latest_raw_frame:{cam_name}")
            
        
        if frame_bytes is not None:
            # Check for latest detections
            detections_json = redis_client.get(f"latest_detections:{cam_name}")
            
            if detections_json:
                try:
                    detections = json.loads(detections_json)
                    # Decode the raw JPEG to draw on it
                    nparr = np.frombuffer(frame_bytes, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    
                    if frame is not None:
                        for det in detections:
                            x1, y1, x2, y2 = det["bbox"]
                            name = det["name"]
                            is_blacklisted = det["is_blacklisted"]
                            
                            if is_blacklisted:
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), -1)
                                cv2.putText(frame, "BLACKLISTED", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                            else:
                                color = (0, 255, 0) if name != "Unknown" else (0, 255, 255)
                                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                cv2.putText(frame, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                        
                        # Re-encode the annotated frame
                        ret, buffer = cv2.imencode('.jpg', frame)
                        if ret:
                            frame_bytes = buffer.tobytes()
                except Exception as e:
                    print(f"Error drawing detections: {e}")

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            # Fallback to local dictionary (Monolithic architecture)
            frame = latest_frames.get(cam_name)
            if frame is not None:
                ret, buffer = cv2.imencode('.jpg', frame)
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        
        # small sleep to avoid maxing out cpu (approx 30 FPS)
        time.sleep(0.033)

@app.get("/api/video_feed/{cam_name}")
async def video_feed(cam_name: str):
    """Provides a live MJPEG stream of the processed video frames."""
    return StreamingResponse(generate_frames(cam_name), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/blacklist")
def get_blacklist(db: Session = Depends(get_db)):
    blacklisted_users = db.query(User).filter(User.is_blacklisted == True).all()
    return [{"id": u.id, "name": u.name} for u in blacklisted_users]


@app.post("/api/blacklist")
async def add_to_blacklist(
    name: str = Form(...), 
    image: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    if not image:
        raise HTTPException(status_code=400, detail="No image uploaded.")
        
    contents = await image.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise HTTPException(status_code=400, detail=f"Could not read image file {image.filename}")
        
    embedding, error = face_engine.get_embeddingsFromImage(img)
    if error:
        raise HTTPException(status_code=400, detail=f"Image {image.filename}: {error}")
        
    embeddings_list = [embedding]
        
    # Process and save the embeddings
    try:
        user = face_engine.register_user(db, name, embeddings_list)
        # Mark as blacklisted right away
        user.is_blacklisted = True
        db.commit()
        # Inform AI engine to reload FAISS
        redis_client.lpush("frame_queue", json.dumps({"command": "reload_faiss"}).encode('utf-8'))
        return {"message": f"User {user.name} added to blacklist successfully.", "user_id": user.id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -- WEBSOCKETS --

async def ws_message_broadcaster():
    while True:
        # Wait for a new message
        message = await ws_queue.get()
        # Broadcast to all connected clients
        for client in list(connected_clients):
            try:
                await client.send_text(message)
            except WebSocketDisconnect:
                connected_clients.remove(client)
            except Exception as e:
                print(f"Error broadcasting to client: {e}")
                connected_clients.remove(client)


@app.on_event("startup")
async def startup_event():
    # Start the background task that broadcasts WebSocket messages
    asyncio.create_task(ws_message_broadcaster())


@app.websocket("/api/stream_events")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.append(websocket)
    try:
        # Keep connection open
        while True:
            # We only send messages, we don't expect to receive them
            await websocket.receive_text() 
    except WebSocketDisconnect:
        connected_clients.remove(websocket)
