import numpy as np
import cv2
import onnxruntime as ort

# ImageNet normalization constants
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_session = None

def _get_session(model_path="mobilenetv3_small.onnx"):
    """Create and cache the ONNX session."""
    global _session
    if _session is None:
        _session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return _session

def _preprocess(img_bgr, size=224):
    """Resize BGR -> RGB, normalize ImageNet, to NCHW float32."""
    img = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - _MEAN) / _STD
    return img.transpose(2, 0, 1)[None, ...]

def embedding_dari_array(img_bgr, model_path="mobilenetv3_small.onnx"):
    """Return L2-normalized 576-d embedding for a BGR image."""
    sess = _get_session(model_path)
    x = _preprocess(img_bgr)
    out = sess.run(["embedding"], {"input": x})[0]
    v = out.reshape(-1).astype(np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

def embedding_dari_path(path, model_path="mobilenetv3_small.onnx"):
    """Return embedding from an image path, or None if unreadable."""
    img = cv2.imread(path)
    if img is None:
        return None
    return embedding_dari_array(img, model_path=model_path)
