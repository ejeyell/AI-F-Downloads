"""Adjustable defaults for the local camera and face swap."""

from pathlib import Path

APP_NAME = "AI Face Camera"
APP_VERSION = "0.1.5"

# Window dimensions in Qt's device-independent pixels.
WINDOW_SIZE = (1120, 740)
MINIMUM_WINDOW_SIZE = (760, 600)

# Capture sizes to offer, in pixels. Include the default in this list.
# If the camera lacks a requested size, the app uses its closest available size.
DEFAULT_RESOLUTION = (640, 480)
RESOLUTIONS = ((320, 240), (640, 480), (800, 600), (1280, 720), (1920, 1080))

# Prefer a camera format that can deliver this frame rate at the selected size.
# The camera controls the capture rate. The UI reports the measured preview FPS.
PREFERRED_CAMERA_FPS = 30
FPS_UPDATE_INTERVAL_MS = 1000

# Allow the driver this long to deliver the first displayable frame.
CAMERA_START_TIMEOUT_MS = 8000

# Limit the photo used for face extraction. Keep the original file on disk.
REFERENCE_PREVIEW_MAX_EDGE = 960
REFERENCE_IMAGE_FILTER = "Portraits (*.png *.jpg *.jpeg *.webp *.bmp)"
# Minimum width of the detected face in the decoded photo, in pixels.
MIN_REFERENCE_FACE_WIDTH = 80

# Local ONNX models. Neither the camera nor the photo requires a network connection.
MODEL_DIR = Path(__file__).resolve().parent / "models"
# Detection uses a square input. Use multiples of 32. Smaller inputs reduce CPU load.
LIVE_DETECTION_SIZE = 320
PHOTO_DETECTION_SIZE = 640
FACE_CONFIDENCE = 0.75
# CPU threads for OpenCV and ONNX Runtime on a four-core laptop.
PROCESSING_THREADS = 2
# Neural synthesis runs alongside tracking. Leave CPU time for the webcam and UI.
SYNTHESIS_THREADS = 3
# Time to blend a refreshed neural prediction into the moving face.
# Set to 0 to show each prediction immediately.
PREDICTION_FADE_MS = 160
# Keep a small set of recent views while a single face is tracked. When the
# closest view is too far from the current angle, wait for a better prediction.
POSE_CACHE_SIZE = 6
MAX_POSE_DIFFERENCE = 38.0  # degrees
# A full detector pass periodically corrects drift from landmark tracking.
DETECTION_INTERVAL = 5  # processed frames
# Use the local Real-ESRGAN model for a 512 px face crop when available.
ENHANCE_FACE = True
# Detail controls for the AI preview only (0 to 1). Lower these if your
# camera has noticeable low-light noise or its own sharpening filter.
FACE_SHARPNESS = 0.50  # Local contrast on generated features.
LIVE_TEXTURE = 0.85  # Fine luminance detail from the current camera frame.

# Width of the gradual transition at the face boundary, relative to face width.
# Use 0.12 to 0.25 for a narrower or wider transition.
FACE_EDGE_FEATHER = 0.14
# Lighting correction radius relative to face width. Smaller values follow more
# of the webcam's local shadows, larger values retain more portrait shading.
LIGHTING_RADIUS = 0.19
# Match the webcam's complexion in the generated face, from 0 to 1.
# Exposure changes during movement are corrected separately.
SKIN_TONE_MATCH = 0.38
