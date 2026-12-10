"""Lightweight ONNX Runtime CPU sentiment classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort

from app.text_utils import l2_normalize


class SentimentClassifier:
    """CPU-only ONNX Runtime wrapper for calibrated binary sentiment classification."""

    def __init__(
        self,
        model_path: str | Path,
        metadata_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self.model_version = "unknown"
        self.embedding_dim = 768
        self.positive_threshold = 0.5
        self.is_loaded = False

        if self.metadata_path and self.metadata_path.exists():
            meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.model_version = str(meta.get("model_version", "unknown"))
            self.embedding_dim = int(meta.get("embedding_dim", 768))
            self.positive_threshold = float(meta.get("positive_threshold", 0.5))

        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model artifact not found at: {self.model_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self.is_loaded = True

    def predict(self, embedding: np.ndarray) -> tuple[Literal["Positive", "Negative"], float]:
        """Classify a single L2-normalized embedding vector into Positive or Negative."""
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, got {vec.shape[0]}"
            )
        norm_vec = l2_normalize(vec).reshape(1, self.embedding_dim)
        outputs = self._session.run(None, {self._input_name: norm_vec})

        raw_probs = outputs[1]
        if isinstance(raw_probs, list) and raw_probs and isinstance(raw_probs[0], dict):
            prob_map = raw_probs[0]
            p_neg = float(prob_map.get(0, 0.0))
            p_pos = float(prob_map.get(1, 0.0))
        else:
            probs_arr = np.asarray(raw_probs, dtype=np.float32).reshape(-1)
            p_neg = float(probs_arr[0])
            p_pos = float(probs_arr[1])

        label: Literal["Positive", "Negative"] = (
            "Positive" if p_pos >= self.positive_threshold else "Negative"
        )
        confidence = float(max(p_neg, p_pos))
        confidence = min(1.0, max(0.0, confidence))
        return label, confidence
