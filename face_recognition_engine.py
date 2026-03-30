import os
import cv2
import faiss
import numpy as np
import insightface
from sqlalchemy.orm import Session
from insightface.app import FaceAnalysis

from database import User

class FaceRecognitionEngine:
    def __init__(self, db_session: Session = None):
        device_id = int(os.getenv("FACE_DEVICE_ID", "-1"))
        device_str = "CPU" if device_id == -1 else f"GPU:{device_id}"
        print(f"Initializing Face Recognition Engine (buffalo_s) on {device_str}...")
        
        # Initialize the buffalo_s model for fast detection and recognition
        self.app = FaceAnalysis(name='buffalo_s')
        # ctx_id: -1 for CPU, 0+ for GPU index
        self.app.prepare(ctx_id=device_id, det_size=(640, 640))
        
        # Determine embedding size based on the model (buffalo_s uses 512)
        self.embedding_dimension = 512
        
        # Initialize FAISS Index (L2 distance is standard for normalized embeddings)
        self.index = faiss.IndexFlatL2(self.embedding_dimension)
        
        # Keep a mapping from FAISS index ID to Database User ID
        self.index_to_user_id = {}
        self.current_index = 0
        
        # Load existing embeddings from database if a session is provided
        if db_session:
            self._load_embeddings_from_db(db_session)
            
    def reload_model(self, db: Session):
        """Clears the FAISS index and memory mappings, and rebuilds from the DB."""
        print("Reloading face embeddings model from DB...")
        self.index.reset()
        self.index_to_user_id.clear()
        self.current_index = 0
        self._load_embeddings_from_db(db)
    
    def _load_embeddings_from_db(self, db: Session):
        """Loads all user embeddings from the database into the FAISS index."""
        print("Loading embeddings from database into FAISS...")
        users = db.query(User).filter(User.embedding != None).all()
        print(f"\n{'ID':<6} {'Name':<20} {'Blacklisted'}")
        print("-" * 36)
        for user in users:
            # print(user)
            print(f"{user.id:<6} {user.name:<20} {user.is_blacklisted}")
            try:
                # Convert comma-separated string back to numpy array
                embedding_list = [float(x) for x in user.embedding.split(',')]
                embedding_np = np.array(embedding_list, dtype=np.float32).reshape(1, -1)
                
                # Normalize just in case
                faiss.normalize_L2(embedding_np)
                
                # Add to FAISS
                self.index.add(embedding_np)
                
                # Map FAISS ID to User ID
                self.index_to_user_id[self.current_index] = user.id
                self.current_index += 1
            except Exception as e:
                print(f"Error loading embedding for user {user.id}: {e}")
        print(f"Loaded {self.current_index} faces into FAISS index.")

    def get_embeddingsFromImage(self, image_np):
        """Extracts and normalizes embeddings from an image."""
        faces = self.app.get(image_np)
        if not faces:
            return None, "No face detected"
        if len(faces) > 1:
            return None, "Multiple faces detected. Please upload an image with only one face."
            
        face = faces[0]
        embedding = face.normed_embedding
        
        # Ensure it's a 2D array for FAISS
        embedding_reshaped = np.array(embedding, dtype=np.float32).reshape(1, -1)
        return embedding_reshaped, None
        
    def register_user(self, db: Session, name: str, embeddings_list):
        """Averages multiple embeddings, normalizes, and saves to DB and FAISS."""
        if not embeddings_list:
            raise ValueError("No embeddings provided.")
            
        # Average the embeddings
        stacked_embeddings = np.vstack(embeddings_list)
        avg_embedding = np.mean(stacked_embeddings, axis=0).reshape(1, -1)
        
        # Normalize the averaged embedding
        faiss.normalize_L2(avg_embedding)
        
        # Convert to comma-separated string for SQLite storage
        embedding_str = ','.join(map(str, avg_embedding.flatten()))
        
        # Save to DB
        new_user = User(name=name, embedding=embedding_str)
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
        
        # Add to FAISS index
        self.index.add(avg_embedding)
        self.index_to_user_id[self.current_index] = new_user.id
        self.current_index += 1
        
        return new_user
        
    def identify_face(self, db: Session, face_embedding, threshold=1.0):
        """
        Searches FAISS for the closest match.
        For L2 distance on normalized vectors, a threshold around 1.0 to 1.2 is typical.
        Lower distance = more similar.
        Returns (User, distance) or (None, distance).
        """
        if self.index.ntotal == 0:
            return None, float('inf')
            
        # Ensure proper shape and type
        embedding_query = np.array(face_embedding, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(embedding_query)
        
        # Search FAISS (k=1 for top match)
        distances, indices = self.index.search(embedding_query, 1)
        
        best_distance = distances[0][0]
        best_index = indices[0][0]
        
        if best_index != -1 and best_distance < threshold:
            user_id = self.index_to_user_id.get(best_index)
            if user_id:
                user = db.query(User).filter(User.id == user_id).first()
                return user, best_distance
                
        return None, best_distance
