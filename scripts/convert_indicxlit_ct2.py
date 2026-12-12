"""Zero-fairseq converter from official AI4Bharat IndicXlit v1.0 Fairseq .pt to CTranslate2 int8.

Reads PyTorch ZIP-serialized checkpoints directly using Python stdlib (`zipfile` + `pickle`)
into NumPy arrays and exports both directions (`en2indic` and `indic2en`) using CTranslate2's
`TransformerSpec` (`int8` quantization), requiring neither `torch` nor `fairseq`.

Usage:
    .venv\\Scripts\\python.exe scripts/convert_indicxlit_ct2.py
"""

from __future__ import annotations

import collections
import io
import json
import math
import pickle
import shutil
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import ctranslate2
import httpx
import numpy as np
from ctranslate2.converters import utils as ct2_utils
from ctranslate2.specs import common_spec, transformer_spec

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "indicxlit_raw"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

RELEASE_URLS: dict[str, str] = {
    "en2indic": "https://github.com/AI4Bharat/IndicXlit/releases/download/v1.0/indicxlit-en-indic-v1.0.zip",
    "indic2en": "https://github.com/AI4Bharat/IndicXlit/releases/download/v1.0/indicxlit-indic-en-v1.0.zip",
}

OUTPUT_DIRS: dict[str, Path] = {
    "en2indic": ARTIFACTS_DIR / "xlit_en2indic_ct2",
    "indic2en": ARTIFACTS_DIR / "xlit_indic2en_ct2",
}

# Official language tag order from AI4Bharat/IndicXlit lang_list.txt (en comes first)
OFFICIAL_LANG_ORDER: tuple[str, ...] = (
    "en",
    "as",
    "bn",
    "brx",
    "gom",
    "gu",
    "hi",
    "kn",
    "ks",
    "mai",
    "ml",
    "mni",
    "mr",
    "ne",
    "or",
    "pa",
    "sa",
    "sd",
    "si",
    "ta",
    "te",
    "ur",
)


class _PlaceholderObj:
    """Stub for serialized argparse.Namespace and fairseq config objects during unpickling."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self.__dict__.update(kwargs)

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _FakeSize(tuple):
    pass


def _rebuild_tensor_v2(
    storage: np.ndarray,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool,
    backward_hooks: Any,
) -> np.ndarray:
    del requires_grad, backward_hooks
    itemsize = storage.itemsize
    byte_strides = tuple(s * itemsize for s in stride)
    view = np.lib.stride_tricks.as_strided(
        storage[storage_offset:],
        shape=tuple(size),
        strides=byte_strides,
    )
    return np.array(view, copy=True)


def _rebuild_parameter(data: Any, requires_grad: bool, backward_hooks: Any) -> Any:
    del requires_grad, backward_hooks
    return data


class _TorchCheckpointUnpickler(pickle.Unpickler):
    """Unpickle PyTorch .pt weights directly to NumPy arrays without importing torch."""

    def __init__(self, file_obj: io.BytesIO, zf: zipfile.ZipFile, prefix: str) -> None:
        super().__init__(file_obj)
        self._zf = zf
        self._prefix = prefix
        self._storages: dict[str, np.ndarray] = {}

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        if module == "torch" and name == "Size":
            return _FakeSize
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module in ("argparse", "omegaconf") or module.startswith(("fairseq", "omegaconf")):
            return _PlaceholderObj
        if module == "torch":
            return name
        return super().find_class(module, name)

    def persistent_load(self, saved_id: tuple[Any, ...]) -> np.ndarray:
        _, data_type, key, _, _ = saved_id
        if key not in self._storages:
            raw = self._zf.read(f"{self._prefix}/data/{key}")
            type_str = str(data_type)
            if "Half" in type_str:
                dt = np.dtype(np.float16)
            elif "Long" in type_str:
                dt = np.dtype(np.int64)
            elif "Int" in type_str:
                dt = np.dtype(np.int32)
            elif "Bool" in type_str:
                dt = np.dtype(np.bool_)
            else:
                dt = np.dtype(np.float32)
            self._storages[key] = np.frombuffer(raw, dtype=dt)
        return self._storages[key]


def load_fairseq_checkpoint_numpy(pt_path: Path) -> dict[str, Any]:
    """Read a PyTorch-serialized Fairseq checkpoint using only stdlib zipfile + pickle."""
    with zipfile.ZipFile(pt_path, "r") as zf:
        names = zf.namelist()
        if not names:
            raise ValueError(f"Empty checkpoint archive: {pt_path}")
        prefix = names[0].split("/")[0]
        pkl_bytes = zf.read(f"{prefix}/data.pkl")
        return _TorchCheckpointUnpickler(io.BytesIO(pkl_bytes), zf, prefix).load()


def _fairseq_sinusoidal_positions(
    num_embeddings: int,
    embedding_dim: int,
    padding_idx: int = 1,
) -> np.ndarray:
    """Match fairseq.modules.SinusoidalPositionalEmbedding.get_embedding exactly."""
    half_dim = embedding_dim // 2
    emb_step = math.log(10000.0) / (half_dim - 1)
    freqs = np.exp(np.arange(half_dim, dtype=np.float32) * -emb_step)
    pos = np.arange(num_embeddings, dtype=np.float32)[:, None] * freqs[None, :]
    emb = np.concatenate([np.sin(pos), np.cos(pos)], axis=1).astype(np.float32)
    if embedding_dim % 2 == 1:
        emb = np.concatenate([emb, np.zeros((num_embeddings, 1), dtype=np.float32)], axis=1)
    emb[padding_idx, :] = 0.0
    # CTranslate2 stores positions starting after padding_idx (matches fairseq.py converter)
    return emb[padding_idx + 1 :]


def _build_fairseq_vocab(dict_path: Path, lang_codes: list[str]) -> list[str]:
    """Construct Fairseq multilingual dictionary tokens ending with __<lang>__ tokens."""
    # Fairseq Dictionary starts with <s>, <pad>, </s>, <unk>; CTranslate2 maps <pad> -> <blank>
    tokens = ["<s>", "<blank>", "</s>", "<unk>"]
    for line in dict_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        sym = line.rsplit(" ", 1)[0]
        tokens.append("<blank>" if sym == "<pad>" else sym)
    for lang in lang_codes:
        tokens.append(f"__{lang}__")
    return tokens


def _set_layer_norm(spec: Any, weights: dict[str, np.ndarray], prefix: str) -> None:
    spec.gamma = weights[f"{prefix}.weight"].astype(np.float32)
    spec.beta = weights[f"{prefix}.bias"].astype(np.float32)


def _set_linear(spec: Any, weights: dict[str, np.ndarray], prefix: str) -> None:
    spec.weight = weights[f"{prefix}.weight"].astype(np.float32)
    bias_key = f"{prefix}.bias"
    if bias_key in weights:
        spec.bias = weights[bias_key].astype(np.float32)


def _set_attention(
    spec: Any,
    weights: dict[str, np.ndarray],
    prefix: str,
    *,
    self_attention: bool,
) -> None:
    if self_attention:
        splits = [common_spec.LinearSpec() for _ in range(3)]
        _set_linear(splits[0], weights, f"{prefix}.q_proj")
        _set_linear(splits[1], weights, f"{prefix}.k_proj")
        _set_linear(splits[2], weights, f"{prefix}.v_proj")
        ct2_utils.fuse_linear(spec.linear[0], splits)
    else:
        _set_linear(spec.linear[0], weights, f"{prefix}.q_proj")
        splits = [common_spec.LinearSpec() for _ in range(2)]
        _set_linear(splits[0], weights, f"{prefix}.k_proj")
        _set_linear(splits[1], weights, f"{prefix}.v_proj")
        ct2_utils.fuse_linear(spec.linear[1], splits)
    _set_linear(spec.linear[-1], weights, f"{prefix}.out_proj")


def _set_ffn(spec: Any, weights: dict[str, np.ndarray], prefix: str) -> None:
    _set_layer_norm(spec.layer_norm, weights, f"{prefix}.final_layer_norm")
    _set_linear(spec.linear_0, weights, f"{prefix}.fc1")
    _set_linear(spec.linear_1, weights, f"{prefix}.fc2")


def download_and_extract_releases() -> None:
    """Download and extract official AI4Bharat IndicXlit v1.0 release archives."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in RELEASE_URLS.items():
        zip_path = RAW_DIR / f"{name}.zip"
        extract_dir = RAW_DIR / name
        if not zip_path.exists():
            print(f"Downloading {name} from {url} ...")
            with httpx.Client(follow_redirects=True, timeout=300.0) as client:
                resp = client.get(url)
                resp.raise_for_status()
                zip_path.write_bytes(resp.content)
            print(f"Saved {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")
        if not (extract_dir / "transformer" / "indicxlit.pt").exists():
            print(f"Extracting {zip_path} -> {extract_dir} ...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)


def _as_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    return vars(obj)


def convert_direction(direction: str) -> dict[str, Any]:
    """Convert one IndicXlit Fairseq checkpoint directory into CTranslate2 int8 format."""
    raw_dir = RAW_DIR / direction
    pt_path = raw_dir / "transformer" / "indicxlit.pt"
    corpus_bin = raw_dir / "corpus-bin"

    ckpt = load_fairseq_checkpoint_numpy(pt_path)
    cfg_root = _as_dict(ckpt["cfg"])
    cfg_model = _as_dict(cfg_root["model"])
    weights: dict[str, np.ndarray] = ckpt["model"]

    found_langs = {
        p.stem.split(".")[1] for p in corpus_bin.glob("dict.*.txt") if p.stem.split(".")[1] != "mlt"
    }
    lang_codes = [lang for lang in OFFICIAL_LANG_ORDER if lang in found_langs]
    if len(lang_codes) != len(found_langs):
        lang_codes.extend(sorted(found_langs - set(lang_codes)))
    en_vocab = _build_fairseq_vocab(corpus_bin / "dict.en.txt", lang_codes)
    mlt_vocab = _build_fairseq_vocab(corpus_bin / "dict.mlt.txt", lang_codes)

    if direction == "en2indic":
        src_vocab, tgt_vocab = en_vocab, mlt_vocab
    elif direction == "indic2en":
        src_vocab, tgt_vocab = mlt_vocab, en_vocab
    else:
        raise ValueError(f"Unsupported direction: {direction}")

    enc_emb = weights["encoder.embed_tokens.weight"].astype(np.float32)
    dec_emb = weights["decoder.embed_tokens.weight"].astype(np.float32)
    if len(src_vocab) != enc_emb.shape[0]:
        raise RuntimeError(f"{direction}: src vocab {len(src_vocab)} != enc emb {enc_emb.shape[0]}")
    if len(tgt_vocab) != dec_emb.shape[0]:
        raise RuntimeError(f"{direction}: tgt vocab {len(tgt_vocab)} != dec emb {dec_emb.shape[0]}")

    enc_layers = int(cfg_model["encoder_layers"])
    dec_layers = int(cfg_model["decoder_layers"])
    heads = int(cfg_model["encoder_attention_heads"])
    embed_dim = int(cfg_model["encoder_embed_dim"])
    max_pos = int(cfg_model.get("max_source_positions", 1024))
    pre_norm = bool(cfg_model["encoder_normalize_before"])
    layernorm_emb = bool(cfg_model.get("layernorm_embedding", False))
    scale_emb = not bool(cfg_model.get("no_scale_embedding", False))
    activation = (
        common_spec.Activation.GELU
        if str(cfg_model.get("activation_fn", "relu")).lower() == "gelu"
        else common_spec.Activation.RELU
    )

    spec = transformer_spec.TransformerSpec.from_config(
        (enc_layers, dec_layers),
        heads,
        pre_norm=pre_norm,
        activation=activation,
        alignment_layer=-1,
        alignment_heads=0,
        layernorm_embedding=layernorm_emb,
    )

    # Encoder tensors
    spec.encoder.embeddings[0].weight = enc_emb
    spec.encoder.scale_embeddings = scale_emb
    spec.encoder.position_encodings.encodings = _fairseq_sinusoidal_positions(
        max_pos + 2, embed_dim, padding_idx=1
    )
    if layernorm_emb:
        _set_layer_norm(spec.encoder.layernorm_embedding, weights, "encoder.layernorm_embedding")
    if "encoder.layer_norm.weight" in weights:
        _set_layer_norm(spec.encoder.layer_norm, weights, "encoder.layer_norm")

    for i in range(enc_layers):
        layer_spec = spec.encoder.layer[i]
        pfx = f"encoder.layers.{i}"
        _set_attention(layer_spec.self_attention, weights, f"{pfx}.self_attn", self_attention=True)
        _set_layer_norm(
            layer_spec.self_attention.layer_norm, weights, f"{pfx}.self_attn_layer_norm"
        )
        _set_ffn(layer_spec.ffn, weights, pfx)

    # Decoder tensors
    spec.decoder.embeddings.weight = dec_emb
    spec.decoder.scale_embeddings = scale_emb
    spec.decoder.position_encodings.encodings = _fairseq_sinusoidal_positions(
        max_pos + 2, embed_dim, padding_idx=1
    )
    if layernorm_emb:
        _set_layer_norm(spec.decoder.layernorm_embedding, weights, "decoder.layernorm_embedding")
    if "decoder.layer_norm.weight" in weights:
        _set_layer_norm(spec.decoder.layer_norm, weights, "decoder.layer_norm")
    spec.decoder.projection.weight = weights["decoder.output_projection.weight"].astype(np.float32)

    for i in range(dec_layers):
        layer_spec = spec.decoder.layer[i]
        pfx = f"decoder.layers.{i}"
        _set_attention(layer_spec.self_attention, weights, f"{pfx}.self_attn", self_attention=True)
        _set_layer_norm(
            layer_spec.self_attention.layer_norm, weights, f"{pfx}.self_attn_layer_norm"
        )
        _set_attention(layer_spec.attention, weights, f"{pfx}.encoder_attn", self_attention=False)
        _set_layer_norm(layer_spec.attention.layer_norm, weights, f"{pfx}.encoder_attn_layer_norm")
        _set_ffn(layer_spec.ffn, weights, pfx)

    spec.register_source_vocabulary(src_vocab)
    spec.register_target_vocabulary(tgt_vocab)
    spec.config.bos_token = "<s>"
    spec.config.eos_token = "</s>"
    spec.config.decoder_start_token = "</s>"
    spec.config.unk_token = "<unk>"
    spec.config.add_source_eos = True
    spec.config.add_source_bos = False

    out_dir = OUTPUT_DIRS[direction]
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec.validate()
    spec.optimize(quantization="int8")
    spec.save(str(out_dir))

    dir_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    return {
        "direction": direction,
        "output_dir": str(out_dir.relative_to(ROOT_DIR)),
        "size_bytes": dir_bytes,
        "src_vocab_size": len(src_vocab),
        "tgt_vocab_size": len(tgt_vocab),
        "layers": [enc_layers, dec_layers],
        "heads": heads,
        "embed_dim": embed_dim,
        "quantization": "int8",
    }


def run_smoke_checks() -> dict[str, list[dict[str, str]]]:
    """Run deterministic smoke translations for both directions across hi, bn, ta, te, mr."""
    en2in = ctranslate2.Translator(str(OUTPUT_DIRS["en2indic"]), device="cpu", compute_type="int8")
    in2en = ctranslate2.Translator(str(OUTPUT_DIRS["indic2en"]), device="cpu", compute_type="int8")

    en2in_cases = [
        ("hi", "namaste", "नमस्ते"),
        ("hi", "bharat", "भारत"),
        ("bn", "aaj", "আজ"),
        ("bn", "pratisangkhyaay", "প্রতিসংখ্যায়"),
        ("ta", "indru", "இன்று"),
        ("te", "telugu", "తెలుగు"),
        ("mr", "maharashtra", "महाराष्ट्र"),
    ]
    in2en_cases = [
        ("hi", "नमस्ते", "namaste"),
        ("hi", "भारत", "bharat"),
        ("bn", "আজ", "aaj"),
        ("ta", "இன்று", "indru"),
        ("te", "తెలుగు", "telugu"),
        ("mr", "महाराष्ट्र", "maharashtra"),
    ]

    results: dict[str, list[dict[str, str]]] = {"en2indic": [], "indic2en": []}

    for lang, src, expected in en2in_cases:
        out = en2in.translate_batch([[f"__{lang}__", *list(src)]], beam_size=4)
        pred = "".join(out[0].hypotheses[0])
        results["en2indic"].append({"lang": lang, "src": src, "pred": pred, "expected": expected})
        if pred != expected:
            raise AssertionError(
                f"en2indic smoke mismatch ({lang}): {src!r} -> {pred!r} != {expected!r}"
            )

    for lang, src, expected in in2en_cases:
        out = in2en.translate_batch([[f"__{lang}__", *list(src)]], beam_size=4)
        pred = "".join(out[0].hypotheses[0])
        results["indic2en"].append({"lang": lang, "src": src, "pred": pred, "expected": expected})

    return results


def main() -> None:
    download_and_extract_releases()
    en2in_info = convert_direction("en2indic")
    in2en_info = convert_direction("indic2en")
    smoke = run_smoke_checks()

    meta_path = ARTIFACTS_DIR / "xlit_metadata.json"
    existing = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    existing.update(
        {
            "model_version": "indicxlit-v1.0-ct2-int8",
            "converted_at_utc": datetime.now(UTC).isoformat(),
            "ctranslate2_version": ctranslate2.__version__,
            "directions": {"en2indic": en2in_info, "indic2en": in2en_info},
            "smoke_checks": smoke,
        }
    )
    meta_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(existing, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
