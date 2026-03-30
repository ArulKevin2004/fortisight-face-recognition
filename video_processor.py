import os
import cv2
import time
import asyncio
import json
import concurrent.futures
from sqlalchemy.orm import Session
from datetime import datetime

class VideoProcessor:
    def __init__(self, engine, db_session, ws_queue, loop, latest_frames=None):
        self.engine = engine
        self.db = db_session
        self.ws_queue = ws_queue
        self.loop = loop
        self.latest_frames = latest_frames
        
        # We process heavy face recognition only every N frames to save CPU load
        self.process_every_n_frames = 5
        self.frame_count = 0
        
        # Thread pool to avoid blocking the video stream
        self.ml_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.is_ml_running = False
        
        # Store active tracked faces
        self.active_tracks = []
        
        # Ensure output directory exists for blacklisted recordings
        self.output_dir = "output_videos"
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.blacklisted_video_writers = {}
        self.stopped = False
        
    def process_stream(self, cam_name: str, source: str):
        print(f"Starting to process stream {source} on camera {cam_name}")
        
        # If the source is a number (like "0" or "1"), treat it as a webcam index
        video_source = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print(f"Error: Cannot open video source {source}")
            return
            
        while not self.stopped:
            ret, frame = cap.read()
            if not ret:
                print("End of video stream or cannot read the frame.")
                break
                
            self.frame_count += 1
            
            # Every N frames, run the heavy face detector in the background
            if self.frame_count % self.process_every_n_frames == 0:
                if not self.is_ml_running:
                    self.is_ml_running = True
                    # Pass a copy of the frame to avoid mutation issues
                    self.ml_executor.submit(self._run_ml_thread, frame.copy(), cam_name)
            else:
                pass
                
            # Draw boxes and save blacklisted streams
            output_frame = self._draw_and_record(frame, cam_name)
            
            if self.latest_frames is not None:
                self.latest_frames[cam_name] = output_frame.copy()
            
            # Since this is running in a sync thread, we just loop sleep if we wanted to
            # But normally we process as fast as possible or cap at frame rate
            
        cap.release()
        self._cleanup_writers()

    def _run_ml_thread(self, frame, cam_name):
        try:
            self._detect_and_recognize(frame, cam_name)
        except Exception as e:
            print(f"Error in ML thread: {e}")
        finally:
            self.is_ml_running = False

    def _detect_and_recognize(self, frame, cam_name):
        # InsightFace detects faces
        faces = self.engine.app.get(frame)
        
        current_tracks = []
        for face in faces:
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox
            
            # Extract embedding
            embedding = face.normed_embedding
            
            # Identify
            user, distance = self.engine.identify_face(self.db, embedding)
            
            name = "Unknown"
            is_blacklisted = False
            
            if user:
                name = user.name
                is_blacklisted = user.is_blacklisted
                
            track_info = {
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "name": name,
                "is_blacklisted": is_blacklisted,
                "timestamp": datetime.now().isoformat(),
                "cam_name": cam_name
            }
            current_tracks.append(track_info)
            
            # Send to websocket queue in a thread-safe way
            self._emit_event(track_info)
            
        self.active_tracks = current_tracks
        
    def _draw_and_record(self, frame, cam_name):
        output_frame = frame.copy()
        blacklisted_present = False
        
        for track in self.active_tracks:
            x1, y1, x2, y2 = track["bbox"]
            name = track["name"]
            
            if track["is_blacklisted"]:
                blacklisted_present = True
                # Obscure face with a black box
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 0, 0), -1)
                cv2.putText(output_frame, "BLACKLISTED", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            else:
                # Normal bounding box
                color = (0, 255, 0) if name != "Unknown" else (0, 255, 255)
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(output_frame, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                
        # Record output video if a blacklisted person is present
        if blacklisted_present:
            self._record_frame(cam_name, output_frame)
            
        return output_frame

    def _record_frame(self, cam_name, frame):
        if cam_name not in self.blacklisted_video_writers:
            # Initialize VideoWriter
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(self.output_dir, f"blacklist_{cam_name}_{timestamp}.mp4")
            
            height, width, _ = frame.shape
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(filename, fourcc, 30.0, (width, height))
            self.blacklisted_video_writers[cam_name] = out
            
        self.blacklisted_video_writers[cam_name].write(frame)

    def _cleanup_writers(self):
        for out in self.blacklisted_video_writers.values():
            out.release()
        self.blacklisted_video_writers.clear()
        
    def _emit_event(self, track_info):
        # Send thread-safely safely to the asyncio queue
        msg = json.dumps(track_info)
        asyncio.run_coroutine_threadsafe(self.ws_queue.put(msg), self.loop)
