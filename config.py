"""Adjustable defaults for the local camera and face swap."""

from pathlib import Path

APP_NAME = "AI Face Camera"
APP_VERSION = "0.1.12"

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
# Select 256 for the v0.1.9 HyperSwap look, or 512 for native SimSwap.
# The UI can switch between installed models independently of camera size.
DEFAULT_SWAP_SIZE = 256
SWAP_MODELS = {256: "hyperswap_1a_256.onnx", 512: "simswap_unofficial_512.onnx"}
IDENTITY_CONVERTER = "crossface_simswap.onnx"


def model_installed(size: int) -> bool:
    return (MODEL_DIR / SWAP_MODELS[size]).is_file() and (
        size != 512 or (MODEL_DIR / IDENTITY_CONVERTER).is_file()
    )


# Older installations may have just one of the two model sets.
SWAP_SIZE = DEFAULT_SWAP_SIZE if model_installed(DEFAULT_SWAP_SIZE) else next(
    (size for size in SWAP_MODELS if model_installed(size)), DEFAULT_SWAP_SIZE
)

# Detection uses a square input. Use multiples of 32. Smaller inputs reduce CPU load.
LIVE_DETECTION_SIZE = 320
PHOTO_DETECTION_SIZE = 640
FACE_CONFIDENCE = 0.75
# CPU threads for OpenCV and ONNX Runtime on a four-core laptop.
PROCESSING_THREADS = 2
# Neural synthesis runs alongside tracking. Leave CPU time for the webcam and UI.
SYNTHESIS_THREADS = 3
# Use the CPU for the large generator on dedicated cards with limited VRAM.
# The selected GPU still runs two-pass enhancement on the generated texture.
HYBRID_VRAM_LIMIT_MB = 2048
# Blend in a second identity pass when the GPU can run the full generator.
# 0 disables this pass. Higher values can soften expressions.
GPU_IDENTITY_REFINEMENT = 0.50
# Keep the generated portrait's proportions while following live expressions.
# 0 attaches every feature to the webcam shape, 1 favors the reference.
REFERENCE_LIKENESS = 0.85
# Guide SimSwap with the portrait's local contrast at matching
# landmarks. 0 uses only the identity vector, 1 gives maximum guidance.
# Guidance fades as the hidden side of the face turns out of view.
REFERENCE_GUIDANCE = 0.82
# Suppress traces of the live face that remain after synthesis (0 to 0.3).
# This applies to near-frontal views and fades as the head turns.
LIVE_IDENTITY_SUPPRESSION = 0.22
# Time to blend a refreshed neural prediction into the moving face.
# Set to 0 to show each prediction immediately.
PREDICTION_FADE_MS = 160
# Keep a small set of recent views while a single face is tracked. When the
# closest view is too far from the current angle, wait for a better prediction.
POSE_CACHE_SIZE = 10
MAX_POSE_DIFFERENCE = 38.0  # degrees
# For larger turns, reproject visible triangles from a more frontal view.
# Never pull a hidden part of a profile across the visible cheek.
REPROJECT_LIMIT = 85.0  # degrees between the cached view and the camera
TRACK_HOLD_SECONDS = 0.22  # allow verified image motion to bridge a missed landmark frame
VIEW_RETENTION_SECONDS = 1.25  # reuse recent angles after a brief loss of tracking
RECOVERY_CONFIDENCE = 0.46  # always verify these weaker detections with the face mesh
# Correct difficult exposure for detection and generation only. The original
# camera panel and the final scene lighting come from the unchanged frame.
AUTO_LIGHTING = True
# The optional local portrait segmenter matches the reference palette.
# Choose "Face", "Head" (hair and skin) or "Person" (also clothing).
DEFAULT_COVERAGE = "Face"
COLOR_TRANSFER = 0.62  # 0 to 1. Keep the live lighting, shading and fabric texture.
SEGMENT_INTERVAL = 0.25  # minimum seconds between background mask updates
# A full detector pass periodically corrects drift from landmark tracking.
DETECTION_INTERVAL = 5  # processed frames
# Fraction of small landmark changes to accept per frame. Lower values steady
# the image. Head movement, speech and blinks can still update immediately.
TRACKING_RESPONSE = 0.18  # 0.05 to 1.0
# Relative movement that makes an eye or lip contour update immediately.
# Lower values follow subtle expressions faster but can reveal webcam noise.
EXPRESSION_MOTION = 0.008  # fraction of face height
# Retain the native face and refine its detail at 1024 px when available.
ENHANCE_FACE = True
ENHANCER_FILE = MODEL_DIR / "realesr-general-x4v3.onnx"
# Blend fine detail with the native model to avoid drawing artificial hair.
ENHANCEMENT_STRENGTH = 0.55  # 0 to 1
# Reuse the full-quality texture only for nearly identical aligned inputs.
# Set to False to run every available neural update, even on still frames.
REUSE_STABLE_TEXTURE = True
# Detail controls for the AI preview only (0 to 1). Lower these if your
# camera has noticeable low-light noise or its own sharpening filter.
FACE_SHARPNESS = 0.30  # Local contrast on generated features.
LIVE_TEXTURE = 0.80  # Fine luminance detail from the current camera frame.

# Width of the gradual transition at the face boundary, relative to face width.
# Use 0.12 to 0.25 for a narrower or wider transition.
FACE_EDGE_FEATHER = 0.135
# Limit how much a mismatched shadow or hair can change the outer rim,
# measured in brightness levels out of 255. Increase for stronger jaw detail.
EDGE_CONTRAST = 5.0
# Radius for matching the nearby camera color along the face outline.
# Smaller values follow local shadows more closely, larger ones smooth noise.
EDGE_TONE_RADIUS = 0.045  # fraction of the face width
# Lighting correction radius relative to face width. Smaller values follow more
# of the webcam's local shadows, larger values retain more portrait shading.
LIGHTING_RADIUS = 0.19
# Follow moving highlights and shadows across the cheeks and nose between
# model updates. 0 keeps only broad exposure correction, 1 follows more
# of the camera's local shading. This does not sharpen the face outline.
LIVE_SHADING = 0.60
# Match the webcam's complexion in the generated face, from 0 to 1.
# Exposure changes during movement are corrected separately.
SKIN_TONE_MATCH = 0.36
