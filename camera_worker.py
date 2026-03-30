import os
import cv2
import time
import json
import redis
import numpy as np
from datetime import datetime

# Environment Variables
CAM_NAME = os.getenv("CAM_NAME", "webcam")
RTSP_URL = os.getenv("RTSP_URL", "0")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
SEND_FPS = int(os.getenv("SEND_FPS", "5"))  # How many frames per second to send to the AI

def main():
    print(f"Starting Worker for Camera: {CAM_NAME}")
    print(f"Source: {RTSP_URL}")
    print(f"Connecting to Redis at {REDIS_URL}")
    
    # Connect to Redis
    try:
        r = redis.from_url(REDIS_URL)
        r.ping()
        print("Connected to Redis successfully.")
    except Exception as e:
        print(f"Failed to connect to Redis: {e}")
        return

    # Parse RTSP URL (use int if it's a digit for local webcams)
    video_source = int(RTSP_URL) if RTSP_URL.isdigit() else RTSP_URL
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error: Could not open video source {RTSP_URL}")
        return

    frame_interval = 1.0 / SEND_FPS
    last_sent_time = time.time()
    
    # Calculate artificial delay required for local video playback
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0 and isinstance(video_source, str) and not video_source.startswith("rtsp://") and not video_source.startswith("http"):
        video_fps = 30.0

    play_at_fps = video_fps if video_fps > 0 and isinstance(video_source, str) and not video_source.startswith("rtsp://") and not video_source.startswith("http") else 0
    sleep_delay = 1.0 / play_at_fps if play_at_fps > 0 else 0

    print(f"Entering capture loop. Target: {SEND_FPS} FPS")
    while True:
        # Check active status
        active_status = r.get(f"camera_active:{CAM_NAME}")
        if active_status is not None and active_status.decode('utf-8') == "false":
            time.sleep(1)
            # Send a clear frame or just delete the key so stream shows nothing/loading
            r.delete(f"latest_raw_frame:{CAM_NAME}")
            r.delete(f"latest_detections:{CAM_NAME}")
            continue

        ret, frame = cap.read()
        if sleep_delay > 0:
            time.sleep(sleep_delay)
            
        if not ret:
            # Reached end of video or error
            if sleep_delay > 0:
                print("End of video file reached. Looping back to start...")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            
            print("Failed to grab frame. Reconnecting in 5 seconds...")
            time.sleep(5)
            cap = cv2.VideoCapture(video_source)
            
            # Recalculate fps and delay for the fresh connection
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            # Fallback to 30fps if OpenCV fails to parse metadata but we know it's a local file
            if video_fps <= 0 and isinstance(video_source, str) and not video_source.startswith("rtsp://") and not video_source.startswith("http"):
                video_fps = 30.0
            
            play_at_fps = video_fps if video_fps > 0 and isinstance(video_source, str) and not video_source.startswith("rtsp://") and not video_source.startswith("http") else 0
            sleep_delay = 1.0 / play_at_fps if play_at_fps > 0 else 0
            continue
            
        current_time = time.time()
        
        # Only send frames at the requested FPS to save network/CPU
        if current_time - last_sent_time >= frame_interval:
            last_sent_time = current_time
            
            # Optional: Resize massive 4K frames down to 720p to save Redis memory
            height, width = frame.shape[:2]
            if width > 1280:
                scale = 1280 / width
                frame = cv2.resize(frame, (1280, int(height * scale)))

            # Compress as JPEG for the raw live feed and the AI queue
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            _, buffer = cv2.imencode('.jpg', frame, encode_param)
            
            # Save raw frame to a rolling ID buffer (expires in 5s)
            frame_id = r.incr(f"frame_counter:{CAM_NAME}")
            r.setex(f"frame:{CAM_NAME}:{frame_id}", 5, buffer.tobytes())
            
            # Keep latest_raw_frame for backwards compatibility
            r.setex(f"latest_raw_frame:{CAM_NAME}", 5, buffer.tobytes())
            
            # Only send frames at the requested FPS to save network/CPU
            # We are already inside the SEND_FPS limiter, so push directly to AI queue.
            
            # Create payload
            payload = {
                "cam_name": CAM_NAME,
                "timestamp": datetime.now().isoformat(),
                # Store the binary image data
            }
            
            # Convert dict to JSON string (without the image)
            metadata = json.dumps(payload)
            
            # Format: <cam_name>|<timestamp>|<jpg_bytes>
            packet = metadata.encode('utf-8') + b"|SPLIT|" + buffer.tobytes()
            
            # Queue name is "frame_queue"
            r.lpush("frame_queue", packet)
            
            # Keep queue size very small (max 2 frames) to prevent AI processing lag
            r.ltrim("frame_queue", 0, 1)

if __name__ == "__main__":
    # Add a small delay on startup to give Redis time to boot in Docker Compose
    time.sleep(2)
    main()
