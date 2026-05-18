"""
ml_pipeline/inference.py
─────────────────────────
GPU-accelerated inference engine for SentryRAM v4.0.

Provides
--------
NetworkIntrusionPredictor – high-level class that:
  * Loads the trained model and artefacts from disk.
  * Pre-processes raw feature dictionaries / numpy arrays.
  * Returns predicted attack type + confidence score.
  * Handles CUDA OOM by retrying on CPU.

Usage example
-------------
>>> from ml_pipeline.inference import NetworkIntrusionPredictor
>>> predictor = NetworkIntrusionPredictor()
>>> result = predictor.predict(features_dict)
>>> print(result["label"], result["confidence"])
"""

import json
import logging
import pickle
import warnings
from typing import Dict, List, Union

import numpy as np
import torch

from . import config
from .device import get_device, clear_cuda_cache
from .model_io import load_checkpoint

logger = logging.getLogger(__name__)


class NetworkIntrusionPredictor:
    """
    Production-ready inference wrapper.

    Attributes
    ----------
    device    : torch.device   GPU or CPU
    model     : IntrusionDetectionNet in eval mode
    scaler    : fitted StandardScaler
    label_map : {class_name: int_index}
    idx_map   : {int_index: class_name}
    """

    def __init__(self, device: torch.device | None = None):
        """
        Load all inference artefacts from disk.

        Parameters
        ----------
        device : optional override; auto-detected if None
        """
        self.device    = device or get_device()
        self.model     = self._load_model()
        self.scaler    = self._load_scaler()
        self.label_map = self._load_label_map()
        self.idx_map   = {v: k for k, v in self.label_map.items()}
        logger.info(
            "NetworkIntrusionPredictor ready — device=%s | classes=%d",
            self.device, len(self.label_map)
        )

    # ── Artefact loading ───────────────────────────────────────────────────────

    def _load_model(self):
        try:
            return load_checkpoint(self.device)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Model not found. {exc}\nRun `python train.py` first."
            ) from exc

    def _load_scaler(self):
        try:
            with open(config.SCALER_FILE, "rb") as f:
                return pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Scaler not found at '{config.SCALER_FILE}'. "
                "Run `python train.py` first."
            )

    def _load_label_map(self) -> Dict[str, int]:
        try:
            with open(config.LABEL_MAP_FILE, "r") as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Label map not found at '{config.LABEL_MAP_FILE}'. "
                "Run `python train.py` first."
            )

    # ── Core inference ────────────────────────────────────────────────────────

    def _preprocess(self, raw: Union[Dict, np.ndarray, List]) -> torch.Tensor:
        """
        Convert raw input to a scaled float32 tensor.

        Accepts
        -------
        dict   : {feature_name: value, ...}
        list   : raw feature values in dataset column order
        ndarray: shape (F,) or (N, F)
        """
        if isinstance(raw, dict):
            arr = np.array(list(raw.values()), dtype=np.float32).reshape(1, -1)
        elif isinstance(raw, list):
            arr = np.array(raw, dtype=np.float32).reshape(1, -1)
        elif isinstance(raw, np.ndarray):
            arr = raw.astype(np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
        else:
            raise TypeError(f"Unsupported input type: {type(raw)}")

        # Replace infinities and NaN (same logic as data_loader)
        arr = np.where(np.isfinite(arr), arr, 0.0)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arr = self.scaler.transform(arr).astype(np.float32)

        return torch.tensor(arr, dtype=torch.float32)

    def predict(
        self,
        raw: Union[Dict, np.ndarray, List],
    ) -> Dict:
        """
        Predict the attack class for one sample (or a batch).

        Parameters
        ----------
        raw : dict | list | np.ndarray
            Single feature vector or a 2D array of multiple samples.

        Returns
        -------
        dict with keys:
            "label"       – predicted class name (str)
            "class_id"    – predicted class index (int)
            "confidence"  – max softmax probability (float)
            "all_probs"   – {class_name: probability} for every class
            "is_attack"   – True if predicted class is not BENIGN
            "uncertain"   – True if confidence < CONFIDENCE_THRESHOLD
        """
        tensor = self._preprocess(raw)

        # CUDA OOM fallback
        try:
            tensor = tensor.to(self.device)
            with torch.no_grad():
                logits = self.model(tensor)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                logger.warning("CUDA OOM during inference — retrying on CPU.")
                clear_cuda_cache()
                cpu = torch.device("cpu")
                self.model.to(cpu)
                tensor = tensor.to(cpu)
                with torch.no_grad():
                    logits = self.model(tensor)
            else:
                raise

        probs     = torch.softmax(logits, dim=1).cpu().numpy()  # (N, C)
        class_ids = probs.argmax(axis=1)                         # (N,)
        confs     = probs.max(axis=1)                            # (N,)

        # Single-sample fast path
        if len(class_ids) == 1:
            cid  = int(class_ids[0])
            name = self.idx_map[cid]
            conf = float(confs[0])
            return {
                "label":      name,
                "class_id":   cid,
                "confidence": conf,
                "all_probs":  {self.idx_map[i]: float(p) for i, p in enumerate(probs[0])},
                "is_attack":  name != "BENIGN",
                "uncertain":  conf < config.CONFIDENCE_THRESHOLD,
            }

        # Batch path – returns list of result dicts
        results = []
        for i, (cid, conf) in enumerate(zip(class_ids, confs)):
            cid  = int(cid)
            name = self.idx_map[cid]
            conf = float(conf)
            results.append({
                "label":      name,
                "class_id":   cid,
                "confidence": conf,
                "all_probs":  {self.idx_map[j]: float(p) for j, p in enumerate(probs[i])},
                "is_attack":  name != "BENIGN",
                "uncertain":  conf < config.CONFIDENCE_THRESHOLD,
            })
        return results  # type: ignore[return-value]

    def predict_batch_numpy(self, X: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
        """
        Batch inference optimised for large numpy arrays.

        Parameters
        ----------
        X : np.ndarray shape (N, F)

        Returns
        -------
        labels : np.ndarray[str]  shape (N,)
        probs  : np.ndarray[float] shape (N,)  max softmax probability
        """
        X = np.where(np.isfinite(X), X, 0.0).astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_scaled = self.scaler.transform(X).astype(np.float32)

        tensor = torch.tensor(X_scaled).to(self.device)
        all_probs = []
        batch_size = config.BATCH_SIZE

        self.model.eval()
        with torch.no_grad():
            for i in range(0, len(tensor), batch_size):
                chunk  = tensor[i : i + batch_size]
                logits = self.model(chunk)
                p      = torch.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(p)

        all_probs_arr = np.concatenate(all_probs, axis=0)
        class_ids     = all_probs_arr.argmax(axis=1)
        confs         = all_probs_arr.max(axis=1)
        labels        = np.array([self.idx_map[i] for i in class_ids])
        return labels, confs
