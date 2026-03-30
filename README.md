# Fortisight Face Recognition (VMS Architecture)

This project is a massively scalable Face Recognition Video Management System (VMS) built on a Microservices architecture. It decouples the heavy AI processing from the real-time video streaming to prevent pipeline bottlenecks and ensure safety.

## Architecture

![Architecture Flowchart](architectural_diagram/architecture_flowchart.png)

### Core Components
1. **NestJS UI (Your App):** Handles the dashboard and user authentication. Spawns "Camera Workers" via the Docker API.
2. **Camera Workers (`camera_worker.py`):** Ultra-lightweight Docker containers. You spin up exactly one of these containers **per camera**. They connect to the RTSP feed, grab frames uniformly (e.g. at 5 FPS), and compress them before pushing to a Redis Queue.
3. **Central AI Brain (`ai_engine.py`):** Only **one** instance runs locally. It constantly listens to the Redis Queue. It grabs the frames uploaded by *all* Camera Workers, runs them through the deep-learning model (`buffalo_s`), and logs recognized faces to the DB or Webhook. 
4. **Registration API (`main.py`):** A fast REST API used exclusively for securely registering new faces and storing their mathematical 512-dimension signatures in the Database / FAISS index.

### Logic Flow

![Sequence Flowchart](architectural_diagram/sequence_flowchart.png)

---

## Setting up on a New Machine (Using `uv`)

This project uses [uv](https://github.com/astral-sh/uv), an extremely fast Python package and environment manager written in Rust, which is 10-100x faster than standard `pip`.

### 1. Prerequisites
- Install Python 3.10+
- Install Redis (`brew install redis` on Mac or run via Docker).

### 2. Install Dependencies

Install `uv` globally:
```bash
pip install uv
```

Initialize the virtual environment and instantly sync all dependencies from the `uv.lock` file:
```bash
uv sync
```

Activate the environment (optional, since uv often self-activates when running scripts, but good practice):
- On macOS/Linux: `source .venv/bin/activate`
- On Windows: `.venv\Scripts\activate`

### 3. Running the Stack Locally (Without Docker)

You need three terminal windows to run the standalone microservices manually:

**Terminal 1: Start Redis Database**
```bash
redis-server
```

**Terminal 2: Start the Central Brain**
```bash
source .venv/bin/activate
python ai_engine.py
```

**Terminal 3: Start a Camera Worker (Webcam)**
```bash
source .venv/bin/activate
export CAM_NAME="MyWebcam"
export RTSP_URL="0" 
python camera_worker.py
```

### 4. Running the Stack in Production (Docker)

To run everything automatically in a completely self-contained Linux environment:
```bash
docker-compose up --build
```
*Note: Your NestJS app can interact dynamically with these containers by calling standard Docker commands under the hood!*