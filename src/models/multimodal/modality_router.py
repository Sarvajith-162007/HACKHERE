"""Phase 10B — Hardened Automatic Input Modality Router.

Fixes Phase 10A bug where missing .jpg/.wav path strings silently routed to "text".
Supports explicit modality declarations, clear errors for missing files and unsupported
file extensions, and normal free-text / scientific-name strings.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".m4a", ".flac", ".aac"}
UNSUPPORTED_FILE_EXTS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".csv", ".tsv", ".parquet",
    ".zip", ".tar", ".gz", ".7z", ".rar",
    ".exe", ".dll", ".bin", ".py", ".json", ".yaml", ".yml", ".txt", ".md",
}
VALID_EXPLICIT_MODALITIES = {"image", "audio", "text", "camera_trap"}

_PATH_LIKE_EXT_RE = re.compile(r"^[A-Za-z0-9_.\-\\/:\s]{1,260}\.[A-Za-z0-9]{2,7}$")


def _looks_like_file_path(s: str) -> tuple[bool, str]:
    """Return (True, lowercase_ext) if `s` looks like a file path rather than prose."""
    stripped = s.strip()
    if not stripped or "\n" in stripped or "\r" in stripped:
        return False, ""
    p = Path(stripped)
    ext = p.suffix.lower()
    if not ext:
        return False, ""
    if ext in IMAGE_EXTS or ext in AUDIO_EXTS or ext in UNSUPPORTED_FILE_EXTS:
        # Guard against prose sentences containing a media word after a dot (e.g., "saw bird.jpg")
        # Only treat as path if no sentence punctuation or has path separator / short filename
        has_sep = ("/" in stripped) or ("\\" in stripped)
        word_count = len(stripped.split())
        if has_sep or word_count <= 4 or _PATH_LIKE_EXT_RE.match(stripped):
            return True, ext
    if ("/" in stripped or "\\" in stripped) and re.fullmatch(r"\.[a-z0-9]{2,7}", ext):
        return True, ext
    return False, ""


def route_input(item: Any, explicit_modality: str | None = None) -> dict[str, Any]:
    """Classify input with structured error reporting for missing or unsupported files."""
    submodality = ""
    if explicit_modality is not None:
        em = str(explicit_modality).strip().lower()
        if em not in VALID_EXPLICIT_MODALITIES:
            return {
                "ok": False,
                "modality": "unknown",
                "submodality": "",
                "source_kind": "explicit_invalid",
                "error": f"Unsupported explicit modality declaration: {explicit_modality!r}. Allowed: {sorted(VALID_EXPLICIT_MODALITIES)}.",
            }
        if em == "camera_trap":
            em = "image"
            submodality = "camera_trap"
        if isinstance(item, Path):
            if not item.exists():
                return {"ok": False, "modality": "unknown", "submodality": submodality, "source_kind": "path", "error": f"Missing {em} file: {item}"}
        elif isinstance(item, str) and em in ("image", "audio"):
            is_fp, _ = _looks_like_file_path(item)
            if is_fp or "/" in item or "\\" in item:
                p = Path(item.strip())
                if not p.exists():
                    return {"ok": False, "modality": "unknown", "submodality": submodality, "source_kind": "path", "error": f"Missing {em} file: {item}"}
        return {"ok": True, "modality": em, "submodality": submodality, "source_kind": "explicit", "error": ""}

    if isinstance(item, Image.Image):
        return {"ok": True, "modality": "image", "submodality": "", "source_kind": "pil_image", "error": ""}

    if isinstance(item, Path):
        ext = item.suffix.lower()
        if ext in IMAGE_EXTS:
            if not item.exists():
                return {"ok": False, "modality": "unknown", "submodality": "", "source_kind": "path", "error": f"Missing image file: {item}"}
            return {"ok": True, "modality": "image", "submodality": "", "source_kind": "path", "error": ""}
        if ext in AUDIO_EXTS:
            if not item.exists():
                return {"ok": False, "modality": "unknown", "submodality": "", "source_kind": "path", "error": f"Missing audio file: {item}"}
            return {"ok": True, "modality": "audio", "submodality": "", "source_kind": "path", "error": ""}
        return {"ok": False, "modality": "unknown", "submodality": "", "source_kind": "path", "error": f"Unsupported file type: '{ext or '(no extension)'}' for {item}"}

    if isinstance(item, str):
        is_fp, ext = _looks_like_file_path(item)
        if is_fp:
            p = Path(item.strip())
            if ext in IMAGE_EXTS:
                if not p.exists():
                    return {"ok": False, "modality": "unknown", "submodality": "", "source_kind": "path_str", "error": f"Missing image file: {item}"}
                return {"ok": True, "modality": "image", "submodality": "", "source_kind": "path_str", "error": ""}
            if ext in AUDIO_EXTS:
                if not p.exists():
                    return {"ok": False, "modality": "unknown", "submodality": "", "source_kind": "path_str", "error": f"Missing audio file: {item}"}
                return {"ok": True, "modality": "audio", "submodality": "", "source_kind": "path_str", "error": ""}
            return {"ok": False, "modality": "unknown", "submodality": "", "source_kind": "path_str", "error": f"Unsupported file type: '{ext}' for {item}"}
        return {"ok": True, "modality": "text", "submodality": "", "source_kind": "text", "error": ""}

    return {"ok": False, "modality": "unknown", "submodality": "", "source_kind": type(item).__name__, "error": f"Unsupported input type: {type(item).__name__}"}


def detect_modality(item: Any, explicit_modality: str | None = None) -> str:
    """Backward-compatible helper returning 'image', 'audio', 'text', or 'unknown'."""
    return route_input(item, explicit_modality=explicit_modality)["modality"]
