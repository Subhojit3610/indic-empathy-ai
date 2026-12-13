"""Self-hosted ONNX Runtime int8 multilingual sentence encoder (zero PyTorch)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from app.text_utils import l2_normalize


class LocalOnnxEmbedder:
    """Memory-lean ONNX Runtime sentence embedder (e.g. multilingual-e5-small int8)."""

    def __init__(
        self,
        model_path: str | Path = "artifacts/encoder/model_int8.onnx",
        tokenizer_path: str | Path = "artifacts/encoder/tokenizer.json",
        *,
        max_length: int = 128,
        prefix: str = "query: ",
        intra_threads: int = 2,
        output_dim: int = 384,
    ) -> None:
        self._model_path = Path(model_path)
        self._tokenizer_path = Path(tokenizer_path)
        self._max_length = max_length
        self._prefix = prefix
        self._intra_threads = intra_threads
        self._output_dim = output_dim

        self._tokenizer: Tokenizer | None = None
        self._session: ort.InferenceSession | None = None
        self._input_names: tuple[str, ...] = ()
        self._loaded = False

        self._load()

    def _load(self) -> None:
        if not (self._model_path.exists() and self._tokenizer_path.exists()):
            return

        tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
        pad_id = tokenizer.token_to_id("<pad>")
        if pad_id is None:
            pad_id = 1
        tokenizer.enable_truncation(max_length=self._max_length)
        tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self._intra_threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(
            str(self._model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._tokenizer = tokenizer
        self._session = session
        self._input_names = tuple(inp.name for inp in session.get_inputs())
        out_shape = session.get_outputs()[0].shape
        if len(out_shape) >= 3 and isinstance(out_shape[-1], int):
            self._output_dim = int(out_shape[-1])
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def embed_batch(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        """Encode a list of texts into L2-normalized float32 embeddings."""
        if not self._loaded or self._tokenizer is None or self._session is None:
            raise RuntimeError("Local ONNX encoder is not loaded")
        if not texts:
            return np.zeros((0, self._output_dim), dtype=np.float32)

        prefixed = [f"{self._prefix}{t}" if self._prefix else t for t in texts]
        n = len(prefixed)
        if n > batch_size:
            order = sorted(range(n), key=lambda idx: len(prefixed[idx]))
        else:
            order = list(range(n))

        out = np.empty((n, self._output_dim), dtype=np.float32)

        for start in range(0, n, batch_size):
            idx_chunk = order[start : start + batch_size]
            batch_texts = [prefixed[i] for i in idx_chunk]
            encodings = self._tokenizer.encode_batch(batch_texts)
            input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)

            feeds: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.array(
                    [enc.type_ids for enc in encodings], dtype=np.int64
                )

            token_embeddings = np.asarray(self._session.run(None, feeds)[0], dtype=np.float32)
            mask = attention_mask[:, :, None].astype(np.float32)
            summed = np.sum(token_embeddings * mask, axis=1)
            counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
            pooled = l2_normalize(summed / counts).astype(np.float32)
            out[idx_chunk] = pooled

        return out

    def embed_sync(self, text: str) -> np.ndarray:
        """Encode a single text synchronously into a 1D L2-normalized float32 vector."""
        return self.embed_batch([text], batch_size=1)[0]

    async def embed(self, text: str) -> np.ndarray:
        """Async interface matching GeminiEmbeddingClient.embed via worker thread offload."""
        return await asyncio.to_thread(self.embed_sync, text)
