"""One-time download of the model files excluded from Git. Run explicitly."""

import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

from config import ENHANCE_FACE, MODEL_DIR


FACEFUSION = "https://huggingface.co/facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e"
MODELS = {
    "selfie_multiclass.onnx": (
        "https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX/resolve/"
        "6db8421a7150ac20558f2c24675078eb3a1a04d0/onnx/model.onnx",
        "35ec1ecd9ee7f85073c99c00020b7f6751b69506eeacf683bc8665f6117f85b0",
    ),
    "yunet.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_detection_yunet/face_detection_yunet_2026may.onnx",
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    ),
    "face_landmarks_detector.onnx": (
        "https://huggingface.co/FreeHugsForRobots/ps-face-landmarks/resolve/"
        "7c463946f31bcb95be863a6dfa4538b235f7248c/face_landmarks_detector.onnx",
        "9c8dbae0cffd7b8e195b7c5e3795bd2a0f206a06b27edf30b2dd6900175c652a",
    ),
    "arcface_w600k_r50.onnx": (
        f"{FACEFUSION}/arcface_w600k_r50.onnx",
        "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1",
    ),
    "inswapper_128.onnx": (
        f"{FACEFUSION}/inswapper_128.onnx",
        "a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7",
    ),
    "realesr-general-x4v3.onnx": (
        "https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/"
        "0e95d93e454cf6b5de9bdf5a1c9e7ec340d38231/onnx/model.onnx",
        "7b10e80021ec3e0ff35017ae5022791879d93a799b2e201e1010a37510202266",
    ),
}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected model contents in {path}. Check the file before retrying.")


def install(path: Path, url: str, digest: str) -> None:
    if path.exists():
        verify(path, digest)
        return
    print(f"Downloading {path.name}…", flush=True)
    with NamedTemporaryFile(dir=MODEL_DIR, suffix=".part", delete=False) as target:
        temporary = Path(target.name)
    try:
        with urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        verify(temporary, digest)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    for name, (url, digest) in MODELS.items():
        if name == "realesr-general-x4v3.onnx" and not ENHANCE_FACE:
            continue
        install(MODEL_DIR / name, url, digest)

    # Byte offset of the final ONNX initializer's raw_data in the exact
    # SHA-256-verified InSwapper file above. Avoid loading a second 555 MB graph.
    matrix = np.fromfile(
        MODEL_DIR / "inswapper_128.onnx", dtype="<f4", count=512 * 512, offset=554244425
    ).reshape(512, 512)
    projection = MODEL_DIR / "inswapper_projection.npy"
    if projection.exists():
        if not np.array_equal(matrix, np.load(projection, allow_pickle=False)):
            raise ValueError(f"Unexpected projection in {projection}. Check the file before retrying.")
    else:
        with NamedTemporaryFile(dir=MODEL_DIR, suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
            np.save(stream, matrix, allow_pickle=False)
        temporary.replace(projection)
    print("Local models verified.")


if __name__ == "__main__":
    main()
