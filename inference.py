"""Load the optional DirectML runtime without replacing the CPU installation."""

from pathlib import Path
import sys

from config import MODEL_DIR
from devices import CPU, Device


def _runtime():
    # The two wheels share an import name. Select one runtime for the
    # process before creating sessions. The DirectML build also supports CPU.
    folder = Path(sys.prefix) / "directml"
    if (folder / "onnxruntime").is_dir():
        sys.path.insert(0, str(folder))
        try:
            import onnxruntime
            return onnxruntime
        except (ImportError, OSError):
            pass
        finally:
            sys.path.pop(0)
    import onnxruntime
    return onnxruntime


ort = _runtime()
DIRECTML = "DmlExecutionProvider"
GPU_AVAILABLE = DIRECTML in ort.get_available_providers()


class DeviceError(RuntimeError):
    """A selected accelerator could not start or complete an inference."""


def session(filename: str, threads: int, device: Device = CPU) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    path = str(MODEL_DIR / filename)
    if device.index is None:
        return ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
    if not GPU_AVAILABLE:
        raise DeviceError("DirectML is unavailable")
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    providers = [(DIRECTML, {"device_id": device.index}), "CPUExecutionProvider"]
    try:
        model = ort.InferenceSession(path, sess_options=options, providers=providers)
        model.disable_fallback()
        if model.get_providers()[0] != DIRECTML:
            raise RuntimeError("ONNX Runtime did not select DirectML")
        return model
    except Exception as error:
        raise DeviceError(f"Could not load {filename} on {device.name}") from error


def run(model, outputs, inputs):
    try:
        return model.run(outputs, inputs)
    except Exception as error:
        if DIRECTML in model.get_providers():
            raise DeviceError("GPU inference failed") from error
        raise
