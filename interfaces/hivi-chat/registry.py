"""Scan HIVI Models/ and decide Colibrì vs llama.cpp for each GGUF.

Every file also gets a ``kind``: ``chat`` models are loaded on the main backend
and listed in the UI; ``embedding`` and ``reranker`` models run as separate
llama-server side services (see aux_services.py) and never take the chat slot.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import gguf_context
from hivi_paths import paths

CHAT = "chat"
EMBEDDING = "embedding"
RERANKER = "reranker"
FIM = "fim"  # base code-completion models: editor autocomplete only, no chat template


def models_root() -> Path:
    """Resolved at call time so HIVI_MODELS_ROOT / storage.yaml changes apply."""
    return paths.models_root()


@dataclass
class ModelEntry:
    id: str
    name: str
    path: str
    quant: str
    params: str
    size_gb: float
    engine: str  # "colibri" | "llama"
    engine_reason: str
    colibri_path: str | None = None
    vision_projector_path: str | None = None
    uncensored: bool = False
    kind: str = CHAT  # "chat" | "embedding" | "reranker" | "fim"
    # Read from the file itself (gguf_context.model_facts); None until known.
    total_params: int | None = None
    active_params: int | None = None
    experts: int = 0
    experts_used: int = 0
    trained_ctx: int | None = None
    thinking: str = "unknown"      # "toggle" | "effort" | "always" | "none" | "unknown"
    efforts: list[str] | None = None  # reasoning_effort values the template accepts
    auto_engine: str = ""          # what HIVI would pick without a pin
    pinned: str | None = None      # "llama" | "colibri" when the user pinned an engine
    facts_pending: bool = False    # real sizes still being read in the background


_IMAGE_DIRS = {"image", "images", "text_encoders", "text_encoder", "vae", "diffusion", "sd", "comfyui"}
_IMAGE_NAME = re.compile(
    r"qwen[-_]?image|flux|sdxl|sd3|stable[-_]?diffusion|\bvae\b|text[-_]?encoder|t5xxl|clip[-_]?l|"
    r"wan2|hunyuan[-_]?(?:dit|video)|lumina|pixart|kolors|z[-_]?image",
    re.IGNORECASE,
)


def _is_image_weights(path: Path, rel: str) -> bool:
    """GGUF files that belong to the image generator, never to the chat picker."""
    parts = {p.lower() for p in Path(rel).parts[:-1]}
    if parts & _IMAGE_DIRS:
        return True
    return bool(_IMAGE_NAME.search(path.stem))


def _kind(name: str, rel: str) -> str:
    """Embedding / reranker GGUFs are retrieval models, not chat models."""
    text = f"{name} {rel}".lower()
    if "rerank" in text:
        return RERANKER
    if "embed" in text:
        return EMBEDDING
    # Base coder models only continue code; in a chat they produce noise.
    if "fim" in text or ("qwen2.5-coder" in text and "instruct" not in text):
        return FIM
    return CHAT


def _quant(name: str) -> str:
    m = re.search(r"(?i)(UD-)?(MXFP4|Q\d+_K(?:_[A-Z]+)?|Q\d+_0|IQ\d+\w*)", name)
    return m.group(0).upper() if m else "?"


def _params(name: str, rel: str) -> str:
    if re.search(r"(?i)qwen3\.6-35b-a3b|35b-a3b", name) or re.search(
        r"(?i)qwen3\.6-35b-a3b|35b-a3b", rel
    ):
        return "35B MoE (~3B active)"
    if re.search(r"(?i)gemma-4-26b-a4b|26b-a4b", name) or re.search(
        r"(?i)gemma-4-26b-a4b|26b-a4b", rel
    ):
        return "26B MoE (~4B active)"
    if re.search(r"(?i)deepseek-coder-v2-lite", name):
        return "16B MoE (~2.4B active)"
    if re.search(r"(?i)qwen3-coder-30b-a3b|30b-a3b", name) or re.search(
        r"(?i)qwen3-coder-30b-a3b|30b-a3b", rel
    ):
        return "30B MoE (~3B active)"
    # Generic "<total>B-A<active>B" MoE naming (e.g. Nemotron Bolt 74B-A9B)
    moe = re.search(r"(?i)(\d+(?:\.\d+)?)b[-_]a(\d+(?:\.\d+)?)b", f"{name} {rel}")
    if moe:
        return f"{moe.group(1)}B MoE (~{moe.group(2)}B active)"
    oss = re.search(r"(?i)gpt-oss-(\d+)", name)
    if oss:
        return f"{oss.group(1)}B MoE"
    m = re.search(r"(?i)(\d+(?:\.\d+)?)[Bb](?:-|_|\.|$)", name)
    if m:
        return f"{m.group(1)}B"
    if "27b" in rel.lower():
        return "27B"
    return "?"


_UNCENSORED_MARKERS = ("uncensored", "abliterat", "heretic", "hauhau", "decensor")


def is_uncensored(*texts: str | None) -> bool:
    """True when any name/path/id marks an uncensored (abliterated/heretic/HauhauCS) build."""
    return any(k in (t or "").lower() for t in texts for k in _UNCENSORED_MARKERS)


def _pick_engine(
    name: str, rel: str, *, has_projector: bool = False, kind: str = CHAT
) -> tuple[str, str]:
    n = name.lower()
    r = rel.lower().replace("\\", "/")
    # `coli serve` is a chat server; embeddings/reranking need llama-server flags.
    if kind == EMBEDDING:
        return "llama", "embedding model → llama-server --embedding (side service)"
    if kind == RERANKER:
        return "llama", "reranker model → llama-server --reranking (side service)"
    # Vision needs llama-server --mmproj; Colibrì has no GGUF projector path.
    if has_projector:
        return "llama", "vision projector found → llama.cpp with --mmproj"
    # Uncensored builds follow their family like any other model. Colibrì imports
    # with --mode link (reads the GGUF's own blocks) and exact top-K routing, so the
    # abliteration edit is kept. The 2026-11-11 "refuses under Colibrì" result
    # compared two different models (Heretic 10/100 refusals vs HauhauCS 0/465)
    # under HIVI's old low-temp / thinking-off settings, not the engine.
    # Explicit llama-only families (Colibrì unsupported)
    if "gpt-oss" in n or "gpt-oss" in r:
        return "llama", "architecture gpt-oss not supported by Colibrì"
    if "qwen2.5" in n or "qwen2.5" in r or "qwen2_" in n:
        return "llama", "architecture qwen2 not supported by Colibrì"
    if "deepseek-coder-v2" in n or "deepseek-coder-v2" in r:
        return "llama", "DeepSeek-Coder-V2 MoE → llama.cpp"
    if "qwen3-coder" in n or "qwen3-coder" in r or "30b-a3b" in n or "30b-a3b" in r:
        return "llama", "Qwen3-Coder MoE → llama.cpp (--cpu-moe)"
    # Colibrì-friendly (qwen3 / qwen35 / ornith). Its expert/trunk tiering is built
    # for models larger than VRAM: 27B Q5 on the RTX 5060 8 GB ran ~3x faster than
    # llama.cpp (benchmarks/27b_comparison/PHASE1_SMOKE_STATUS.md).
    if any(k in n or k in r for k in ("qwen3.8", "qwen3.6", "qwen3.5", "ornith", "qwen3-")):
        return "colibri", "qwen3.5/3.6/3.8 family → Colibrì (tiered GPU/RAM, faster on 8 GB)"
    if "qwen3" in n or "qwen3" in r:
        return "colibri", "qwen3 family → Colibrì"
    return "llama", "default to llama.cpp"


# --------------------------------------------------------------------------- #
# Per-model engine pins (data/run/hivi_engines.json), set from /api/engine
# --------------------------------------------------------------------------- #

ENGINES = ("llama", "colibri")


def _pins_file() -> Path:
    return paths.data_root() / "run" / "hivi_engines.json"


def engine_pins() -> dict[str, str]:
    try:
        raw = json.loads(_pins_file().read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): v for k, v in raw.items() if v in ENGINES}


def set_engine_pin(model_id: str, engine: str | None) -> dict[str, str]:
    """Pin a model to an engine; ``None`` / "auto" removes the pin."""
    pins = engine_pins()
    if engine in (None, "", "auto"):
        pins.pop(model_id, None)
    elif engine in ENGINES:
        pins[model_id] = engine
    else:
        raise ValueError(f"engine must be one of {ENGINES} or 'auto'")
    f = _pins_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(pins, indent=2, sort_keys=True), encoding="utf-8")
    clear_scan_cache()
    return pins


def _display_name(stem: str, rel: str) -> str:
    low = rel.lower().replace("\\", "/")
    if "mmproj-" in stem.lower():
        return "Qwen3.6 Vision Projector (mmproj F16)"
    if "qwen3.6-35b-a3b-uncensored-heretic" in low:
        return "Qwen3.6-35B-A3B Heretic"
    if "qwen3.6-35b-a3b" in low:
        return "Qwen3.6-35B-A3B"
    if "gemma-4-26b-a4b" in low:
        return "Gemma 4 26B-A4B IT"
    if "qwen3.5-9b" in low:
        return "Qwen3.5-9B"
    if "gpt-oss" in low:
        return "GPT-OSS-20B"
    if "rvn" in stem.lower() or "heretic-abliterated-uncensored" in low:
        return "Qwen3.8-27B RVN Heretic"
    if "jonathan-coletti" in low:
        return "Qwen3.8-27B Coletti Uncensored"
    if "unsloth" in low and "27b" in low:
        return "Qwen3.8-27B Unsloth"
    if "hivemind" in low:
        return "Qwen3-8B Hivemind Heretic"
    s = stem
    s = re.sub(r"(?i)[-.](UD-)?(MXFP4|Q\d+_K(?:_[A-Z]+)?|Q\d+_0|IQ\d+\w*|imat)$", "", s)
    s = s.replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def _find_projector(gguf: Path) -> Path | None:
    """A vision projector (mmproj-*.gguf) living in the model's own folder."""
    for candidate in sorted(gguf.parent.glob("mmproj*.gguf")):
        if candidate.is_file():
            return candidate
    return None


# Every chat message looked up the model several times (alias resolve, uncensored
# check, route hint), and each lookup walked the whole Models folder. A short-lived
# cache keeps that off the hot path; new GGUF files still show up within seconds.
_SCAN_TTL_S = float(os.environ.get("HIVI_SCAN_TTL_S", "10") or 10)
_SCAN_CACHE: dict[str, tuple[float, list[ModelEntry]]] = {}
_SCAN_LOCK = threading.Lock()


def clear_scan_cache() -> None:
    with _SCAN_LOCK:
        _SCAN_CACHE.clear()


def scan_models(root: Path | None = None) -> list[ModelEntry]:
    models_dir = Path(root) if root is not None else models_root()
    key = str(models_dir.resolve()) if models_dir.exists() else str(models_dir)
    now = time.monotonic()
    with _SCAN_LOCK:
        hit = _SCAN_CACHE.get(key)
        if hit and now - hit[0] < _SCAN_TTL_S:
            return list(hit[1])
    out = _scan_models_uncached(models_dir)
    with _SCAN_LOCK:
        _SCAN_CACHE[key] = (time.monotonic(), out)
    return list(out)


def _scan_models_uncached(models_dir: Path) -> list[ModelEntry]:
    out: list[ModelEntry] = []
    if not models_dir.exists():
        return out
    pins = engine_pins()
    unknown: list[str] = []
    for gguf in sorted(models_dir.rglob("*.gguf")):
        rel = str(gguf.relative_to(models_dir))
        stem = gguf.stem
        if stem.lower().startswith("mmproj"):
            continue
        if _is_image_weights(gguf, rel):
            continue  # diffusion models, VAEs and text encoders are not chat models
        mid = re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()
        kind = _kind(stem, rel)
        # Retrieval models never take a vision projector.
        projector = _find_projector(gguf) if kind == CHAT else None
        if _is_later_split_part(gguf):
            continue  # parts 2..N of a split model belong to part 1
        engine, reason = _pick_engine(stem, rel, has_projector=projector is not None, kind=kind)
        auto_engine = engine
        pin = pins.get(mid) if kind == CHAT else None
        if pin and pin != engine:
            engine, reason = pin, f"pinned to {pin} (auto would pick {engine}: {reason})"
        colibri = gguf.with_suffix(".colibri")
        # also accept NAME.colibri next to file with same stem
        if not colibri.exists():
            alt = gguf.parent / f"{stem}.colibri"
            colibri = alt if alt.exists() else colibri
        known, facts = gguf_context.cached_facts(gguf) if kind == CHAT else (True, None)
        if not known:
            unknown.append(str(gguf))
        facts = facts or {}
        out.append(
            ModelEntry(
                id=mid,
                name=_display_name(stem, rel),
                path=str(gguf),
                quant=_quant(stem),
                params=gguf_context.params_label(facts) or _params(stem, rel),
                total_params=facts.get("total_params"),
                active_params=facts.get("active_params"),
                experts=int(facts.get("experts") or 0),
                experts_used=int(facts.get("experts_used") or 0),
                trained_ctx=facts.get("trained_ctx"),
                thinking=facts.get("thinking") or ("unknown" if not known else "none"),
                efforts=facts.get("efforts"),
                auto_engine=auto_engine,
                pinned=pin if pin in ("llama", "colibri") else None,
                facts_pending=not known,
                size_gb=round(gguf.stat().st_size / (1024**3), 2),
                engine=engine,
                engine_reason=reason,
                colibri_path=str(colibri) if colibri.exists() else None,
                uncensored=kind == CHAT and is_uncensored(stem, rel),
                vision_projector_path=str(projector) if projector else None,
                kind=kind,
            )
        )
    if unknown:
        # Read the real sizes off the files on a side thread; the next scan has them.
        gguf_context.warm(unknown, on_done=clear_scan_cache)
    return out


_SPLIT_PART = re.compile(r"-(\d{5})-of-\d{5}$", re.IGNORECASE)


def _is_later_split_part(gguf: Path) -> bool:
    m = _SPLIT_PART.search(gguf.stem)
    return bool(m) and int(m.group(1)) > 1


def models_as_dicts(kind: str | None = CHAT) -> list[dict]:
    """Light → heavy (file size), then name for ties. ``kind=None`` returns everything."""
    models = [m for m in scan_models() if kind is None or m.kind == kind]
    models.sort(key=lambda m: (m.size_gb, m.name.lower()))
    return [asdict(m) for m in models]


def get_model(model_id: str) -> ModelEntry | None:
    for m in scan_models():
        if m.id == model_id:
            return m
    return None