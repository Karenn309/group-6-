import logging
import importlib
import numpy as np
from PIL import Image
import io
import os

logger = logging.getLogger(__name__)

class ModelService:
    def __init__(self, model_path, img_size=(224, 224), threshold=0.5):
        """Service that loads and serves a trained model for tumor detection."""
        self.img_size = img_size
        self.threshold = threshold
        self.class_names = ["No Tumor", "Tumor"]
        self.model_path = model_path
        self.model = None
        self._loader_pkg_choice = ("tensorflow.keras.models", "keras.models")
        self.load_error = None

    def _discover_loader(self):
        """Try to import a load_model function from keras or tensorflow.keras."""
        for pkg in self._loader_pkg_choice:
            try:
                mod = importlib.import_module(pkg)
                loader = getattr(mod, "load_model", None)
                if loader:
                    logger.info("Using model loader from %s", pkg)
                    return loader
            except Exception:
                continue

        msg = "Could not find a Keras/TensorFlow model loader. Install 'tensorflow' or 'keras'."
        logger.error(msg)
        raise ImportError(msg)

    def _load_model_if_needed(self):
        """Lazy-load the model. Supports SavedModel, .h5, and .keras formats."""
        if self.model is not None:
            return

        # Check if model path is a directory (SavedModel format)
        if os.path.isdir(self.model_path):
            try:
                from keras.layers import TFSMLayer
                logger.info("Detected TensorFlow SavedModel directory. Using TFSMLayer.")
                self.model = TFSMLayer(self.model_path, call_endpoint="serving_default")
                logger.info("Model loaded successfully via TFSMLayer from %s", self.model_path)
                return
            except Exception as exc:
                logger.exception("Failed to load SavedModel via TFSMLayer")
                self.load_error = str(exc)
                raise

        # Otherwise, assume .keras or .h5 file
        try:
            loader = self._discover_loader()
            self.model = loader(self.model_path)
            logger.info("Loaded model file from %s", self.model_path)
        except Exception as exc:
            logger.exception("Failed to load model from %s", self.model_path)
            self.load_error = str(exc)
            raise

    def preprocess(self, image_bytes):
        """Convert raw image bytes into model-ready tensor."""
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img = img.resize(self.img_size)
            arr = np.array(img).astype("float32") / 255.0
            arr = np.expand_dims(arr, axis=0)
            return arr
        except Exception:
            logger.exception("Error preprocessing image")
            raise

    def predict(self, image_bytes):
        """Run model inference and return result."""
        x = self.preprocess(image_bytes)

        if self.model is None:
            try:
                self._load_model_if_needed()
            except Exception as exc:
                raise RuntimeError(f"Model not available: {self.load_error or exc}")

        preds = self.model.predict(x)
        preds = np.array(preds)
        preds = np.squeeze(preds)

        # Determine label and probability
        prob, label_idx = None, 0

        if preds.ndim == 0:
            prob = float(preds)
            label_idx = int(prob > self.threshold)
        elif preds.ndim == 1:
            if preds.size == 1:
                prob = float(preds[0])
                label_idx = int(prob > self.threshold)
            elif preds.size == 2:
                prob = float(preds[1])
                label_idx = int(prob > self.threshold)
            else:
                label_idx = int(np.argmax(preds))
                prob = float(preds[label_idx])
        else:
            try:
                label_idx = int(np.argmax(preds, axis=-1).item())
                prob = float(preds[..., label_idx].item())
            except Exception:
                logger.exception("Unexpected prediction shape: %s", preds.shape)
                prob = float(np.squeeze(preds).flat[0])
                label_idx = int(prob > self.threshold)

        label = self.class_names[label_idx] if label_idx < len(self.class_names) else f"class_{label_idx}"

        result = {
            "label": label,
            "probability": prob,
            "raw": preds.tolist() if isinstance(preds, np.ndarray) else None
        }

        return result
