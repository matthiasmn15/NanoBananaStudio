# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "google-genai>=3.8.0",
#   "pillow>=10.0.0",
# ]
# ///
"""Local web GUI backend for nb3.py (Nano Banana 3 Studio).

Run with:
    uv run nb3_studio.py
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import os
import re
import sys
import time
import urllib.parse
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter

import nb3

BASE_DIR = Path(__file__).resolve().parent
STUDIO_HTML = BASE_DIR / "studio.html"
OUT_ROOT = (BASE_DIR / nb3.DEFAULT_OUT_DIR).resolve()
UPLOAD_DIR = OUT_ROOT / "_uploads"
HISTORY_DIR = OUT_ROOT / "_history"
BILLING_FILE = OUT_ROOT / "_billing.json"

# Official Paid-Tier token pricing (USD per 1M tokens)
MODEL_PRICING_USD_PER_M: dict[str, dict[str, float]] = {
    "gemini-nano-banana-3": {
        "input": 1.50,
        "output_image": 30.00,
        "output_text": 7.50,
        "thought": 7.50,
    },
    "gemini-4-hydrogen": {
        "input": 0.30,
        "output_image": 2.50,
        "output_text": 2.50,
        "thought": 2.50,
    },
}
DEFAULT_PRICING = MODEL_PRICING_USD_PER_M["gemini-nano-banana-3"]
FALLBACK_IMAGE_TOKENS = {"1K": 1120, "2K": 1680, "4K": 3780, "8K": 11340}


def _load_billing() -> dict[str, Any]:
    _ensure_dirs()
    default = {
        "starting_credits_usd": 0.0,
        "currency": "USD",
        "usd_to_eur": 0.92,
        "events": [],
    }
    if not BILLING_FILE.is_file():
        return default
    try:
        data = json.loads(BILLING_FILE.read_text(encoding="utf-8"))
        for k, v in default.items():
            data.setdefault(k, v)
        return data
    except Exception:
        return default


def _save_billing(data: dict[str, Any]) -> None:
    _ensure_dirs()
    BILLING_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _extract_usage_and_cost(
    interaction: Any,
    model: str,
    size: str | None = None,
    num_images: int = 0,
) -> dict[str, Any]:
    usage = getattr(interaction, "usage", None)
    input_tokens = int(getattr(usage, "total_input_tokens", 0) or 0) if usage else 0
    output_tokens = int(getattr(usage, "total_output_tokens", 0) or 0) if usage else 0
    thought_tokens = int(getattr(usage, "total_thought_tokens", 0) or 0) if usage else 0
    total_tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0

    out_image_tokens = 0
    out_text_tokens = 0
    if usage:
        for mod in getattr(usage, "output_tokens_by_modality", None) or []:
            m_name = str(getattr(mod, "modality", "") or "").lower()
            m_tok = int(getattr(mod, "tokens", 0) or 0)
            if "image" in m_name:
                out_image_tokens += m_tok
            else:
                out_text_tokens += m_tok

    estimated = False
    if out_image_tokens == 0 and out_text_tokens == 0:
        if num_images > 0:
            est_img = FALLBACK_IMAGE_TOKENS.get((size or "2K").upper(), 1680) * num_images
            if output_tokens > 0:
                out_image_tokens = min(output_tokens, est_img)
                out_text_tokens = max(0, output_tokens - out_image_tokens)
            else:
                out_image_tokens = est_img
                estimated = True
        else:
            out_text_tokens = output_tokens

    if total_tokens == 0:
        total_tokens = input_tokens + out_image_tokens + out_text_tokens + thought_tokens

    rates = MODEL_PRICING_USD_PER_M.get(model, DEFAULT_PRICING)
    cost_usd = (
        (input_tokens / 1_000_000.0) * rates["input"]
        + (out_image_tokens / 1_000_000.0) * rates["output_image"]
        + (out_text_tokens / 1_000_000.0) * rates["output_text"]
        + (thought_tokens / 1_000_000.0) * rates["thought"]
    )
    return {
        "input_tokens": input_tokens,
        "output_image_tokens": out_image_tokens,
        "output_text_tokens": out_text_tokens,
        "thought_tokens": thought_tokens,
        "total_tokens": total_tokens,
        "cost_usd": round(cost_usd, 6),
        "estimated": estimated,
    }


def _record_billing_event(
    mode: str,
    model: str,
    size: str | None,
    usage_info: dict[str, Any],
) -> None:
    data = _load_billing()
    data["events"].insert(
        0,
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": mode,
            "model": model,
            "size": size or "-",
            **usage_info,
        },
    )
    data["events"] = data["events"][:500]
    _save_billing(data)


def _billing_summary() -> dict[str, Any]:
    data = _load_billing()
    events = data.get("events") or []
    today_prefix = datetime.now().strftime("%Y-%m-%d")
    spent_total = sum(float(e.get("cost_usd") or 0.0) for e in events)
    spent_today = sum(
        float(e.get("cost_usd") or 0.0)
        for e in events
        if str(e.get("timestamp", "")).startswith(today_prefix)
    )
    total_tokens = sum(int(e.get("total_tokens") or 0) for e in events)
    starting = float(data.get("starting_credits_usd") or 0.0)
    return {
        "starting_credits_usd": round(starting, 4),
        "spent_total_usd": round(spent_total, 6),
        "spent_today_usd": round(spent_today, 6),
        "remaining_usd": round(max(0.0, starting - spent_total), 4) if starting > 0 else None,
        "total_calls": len(events),
        "total_tokens": total_tokens,
        "currency": data.get("currency", "USD"),
        "usd_to_eur": float(data.get("usd_to_eur") or 0.92),
        "events": events[:40],
        "pricing": MODEL_PRICING_USD_PER_M,
    }


def _ensure_dirs() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)


def _safe_filename(name: str, fallback: str = "image.png") -> str:
    base = Path(name or fallback).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned or fallback


def _to_rel_url(path: Path) -> str:
    resolved = path.resolve()
    rel = resolved.relative_to(OUT_ROOT)
    return "/files/" + urllib.parse.quote(rel.as_posix())


def _resolve_existing_file(rel_url_or_path: str) -> Path:
    raw = rel_url_or_path.strip()
    if raw.startswith("/files/"):
        raw = urllib.parse.unquote(raw[len("/files/"):])
    candidate = (OUT_ROOT / raw).resolve()
    if not str(candidate).startswith(str(OUT_ROOT)):
        raise ValueError("Invalid file path outside output directory.")
    if not candidate.is_file():
        raise FileNotFoundError(f"File not found: {raw}")
    return candidate


def _save_data_url(data_url: str, original_name: str, prefix: str) -> Path:
    if "," not in data_url:
        raise ValueError("Invalid data URL payload.")
    header, b64 = data_url.split(",", 1)
    raw = base64.b64decode(b64)
    mime = "image/png"
    if header.startswith("data:") and ";" in header:
        mime = header[5:].split(";", 1)[0]
    ext = nb3._ext_for_mime(mime)
    safe = _safe_filename(original_name, f"{prefix}{ext}")
    stem = Path(safe).stem
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest = UPLOAD_DIR / f"{prefix}_{stamp}_{stem}{ext}"
    dest.write_bytes(raw)
    return dest


def _materialize_input(item: dict[str, Any], prefix: str) -> Path:
    if item.get("existing_url"):
        return _resolve_existing_file(str(item["existing_url"]))
    if item.get("data_url"):
        return _save_data_url(
            str(item["data_url"]),
            str(item.get("name") or f"{prefix}.png"),
            prefix=prefix,
        )
    raise ValueError("Input item must include either 'data_url' or 'existing_url'.")


def _edge_bleed_rgb(rgba: Image.Image) -> Image.Image:
    """Flatten RGBA to opaque RGB by bleeding local edge colors into transparent areas.

    Avoids the white/black halo caused by compositing semi-transparent edges onto
    a solid white or black background before sending to masked editing.
    """
    w, h = rgba.size
    # Compute color bleed on a compact pyramid (max 256px) so it stays <30ms even for 8K images
    scale = min(1.0, 256.0 / max(w, h))
    sw = max(1, int(round(w * scale)))
    sh = max(1, int(round(h * scale)))
    small = rgba.resize((sw, sh), Image.Resampling.BILINEAR) if scale < 1.0 else rgba.copy()

    sr, sg, sb, sa = small.split()
    # Premultiply RGB by alpha so transparent pixels contribute 0 color weight
    pr = ImageChops.multiply(sr, sa)
    pg = ImageChops.multiply(sg, sa)
    pb = ImageChops.multiply(sb, sa)

    # Multi-pass premultiplied blur -> unpremultiply fills transparent regions with true edge colors
    for radius in (2, 6, 16):
        br = pr.filter(ImageFilter.GaussianBlur(radius=radius)).tobytes()
        bg = pg.filter(ImageFilter.GaussianBlur(radius=radius)).tobytes()
        bb = pb.filter(ImageFilter.GaussianBlur(radius=radius)).tobytes()
        ba = sa.filter(ImageFilter.GaussianBlur(radius=radius)).tobytes()

        nr = bytearray(len(ba))
        ng = bytearray(len(ba))
        nb = bytearray(len(ba))
        na = bytearray(len(ba))
        for i, a_val in enumerate(ba):
            if a_val > 0:
                nr[i] = min(255, (br[i] * 255) // a_val)
                ng[i] = min(255, (bg[i] * 255) // a_val)
                nb[i] = min(255, (bb[i] * 255) // a_val)
                na[i] = 255
        bleed_small = Image.merge(
            "RGBA",
            (
                Image.frombytes("L", (sw, sh), bytes(nr)),
                Image.frombytes("L", (sw, sh), bytes(ng)),
                Image.frombytes("L", (sw, sh), bytes(nb)),
                Image.frombytes("L", (sw, sh), bytes(na)),
            ),
        )
        small = Image.alpha_composite(bleed_small, small)
        sr, sg, sb, sa = small.split()
        pr = ImageChops.multiply(sr, sa)
        pg = ImageChops.multiply(sg, sa)
        pb = ImageChops.multiply(sb, sa)

    fallback = Image.new("RGBA", (sw, sh), (128, 128, 128, 255))
    bg_small = Image.alpha_composite(fallback, small)
    bg_full = bg_small.resize((w, h), Image.Resampling.BILINEAR) if scale < 1.0 else bg_small
    return Image.alpha_composite(bg_full, rgba).convert("RGB")


def _flatten_alpha_to_rgb(path: Path, use_edge_bleed: bool = True) -> tuple[Path, bool]:
    """Convert RGBA/LA/palette-alpha base images to opaque RGB PNG for masked editing.

    Returns (path_to_use, had_transparency) where had_transparency is True if
    the original image actually contained any non-opaque pixels (alpha < 255).
    """
    with Image.open(path) as img:
        has_alpha = img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        )
        if not has_alpha:
            return path, False
        rgba = img.convert("RGBA")
        alpha_min, _ = rgba.getchannel("A").getextrema()
        had_transparency = alpha_min < 255
        if had_transparency:
            if use_edge_bleed:
                flat = _edge_bleed_rgb(rgba)
            else:
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                flat = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            flat = rgba.convert("RGB")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        dest = UPLOAD_DIR / f"rgb_{stamp}_{path.stem}.png"
        flat.save(dest, format="PNG")
        return dest, had_transparency


def _defringe_white_matte(rgba: Image.Image, alpha_floor: int = 12) -> Image.Image:
    """Remove white-matte halo from semi-transparent edge pixels (0 < alpha < 250).

    Reverses white premultiplication: C_true = (C_obs - (1 - a) * 255) / a.
    Pure white objects stay (255, 255, 255); dark/colored edges lose their white fringe.
    """
    w, h = rgba.size
    raw = bytearray(rgba.tobytes())
    n = len(raw)
    for i in range(0, n, 4):
        a = raw[i + 3]
        if a == 0 or a >= 250:
            continue
        if a < alpha_floor:
            raw[i + 3] = 0
            continue
        # Fast integer un-matte against white (255):
        # c_true = (c_obs * 255 - (255 - a) * 255) // a
        inv = (255 - a) * 255
        r = (raw[i] * 255 - inv) // a
        g = (raw[i + 1] * 255 - inv) // a
        b = (raw[i + 2] * 255 - inv) // a
        raw[i] = 0 if r < 0 else (255 if r > 255 else r)
        raw[i + 1] = 0 if g < 0 else (255 if g > 255 else g)
        raw[i + 2] = 0 if b < 0 else (255 if b > 255 else b)
    return Image.frombytes("RGBA", (w, h), bytes(raw))


def _composite_soft_boxes(
    out_path: Path,
    orig_base_path: Path,
    boxes: list[dict[str, Any]],
    defringe: bool = True,
) -> None:
    """Keep exact untouched original RGBA outside the selected soft-mask box(es)."""
    if out_path.suffix.lower() != ".png":
        return
    with Image.open(out_path) as out_img, Image.open(orig_base_path) as orig_img:
        out_rgba = out_img.convert("RGBA")
        if defringe:
            out_rgba = _defringe_white_matte(out_rgba)
        w, h = out_rgba.size

        orig_rgba = orig_img.convert("RGBA")
        if orig_rgba.size != (w, h):
            orig_rgba = orig_rgba.resize((w, h), Image.Resampling.LANCZOS)

        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        for b in boxes:
            coords = b.get("box_2d") or []
            if len(coords) != 4:
                continue
            ymin, xmin, ymax, xmax = coords
            x0 = max(0, min(w - 1, int(round(xmin * w / 1000))))
            y0 = max(0, min(h - 1, int(round(ymin * h / 1000))))
            x1 = max(0, min(w - 1, int(round(xmax * w / 1000))))
            y1 = max(0, min(h - 1, int(round(ymax * h / 1000))))
            if x1 > x0 and y1 > y0:
                draw.rectangle([x0, y0, x1, y1], fill=255)

        feather = max(3, round(min(w, h) * 0.005))
        soft_mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
        merged = Image.composite(out_rgba, orig_rgba, soft_mask)
        merged.save(out_path, format="PNG")


def _restore_alpha_outside_mask(
    out_path: Path,
    orig_base_path: Path,
    mask_path: Path,
    defringe: bool = True,
) -> None:
    """Keep exact original RGBA outside the edited mask (eliminates edge fringing)."""
    if out_path.suffix.lower() != ".png":
        return
    with Image.open(out_path) as out_img, Image.open(orig_base_path) as orig_img, Image.open(mask_path) as mask_img:
        out_rgba = out_img.convert("RGBA")
        if defringe:
            out_rgba = _defringe_white_matte(out_rgba)
        target_size = out_rgba.size

        orig_rgba = orig_img.convert("RGBA")
        if orig_rgba.size != target_size:
            orig_rgba = orig_rgba.resize(target_size, Image.Resampling.LANCZOS)

        mask_l = mask_img.convert("L")
        if mask_l.size != target_size:
            mask_l = mask_l.resize(target_size, Image.Resampling.NEAREST)
        mask_bin = mask_l.point(lambda v: 255 if v > 127 else 0)
        soft_mask = mask_bin.filter(ImageFilter.GaussianBlur(radius=1.5))

        merged = Image.composite(out_rgba, orig_rgba, soft_mask)
        merged.save(out_path, format="PNG")


def _defringe_png_file(path: Path) -> None:
    if path.suffix.lower() != ".png":
        return
    with Image.open(path) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            out = _defringe_white_matte(img.convert("RGBA"))
            out.save(path, format="PNG")


def _render_soft_mask_guide(base_path: Path, boxes: list[dict[str, Any]]) -> Path:
    """Draw bright red/magenta bounding boxes on a copy of base_path as a visual guide (Image 2).

    This lets Nano Banana 3 edit an untouched RGBA base image natively without
    requiring the hard-mask API annotation that rejects RGBA inputs.
    """
    with Image.open(base_path) as img:
        rgba = img.convert("RGBA")
        w, h = rgba.size
        # Composite onto neutral dark slate so red boxes pop clearly even over transparent regions
        bg = Image.new("RGBA", (w, h), (28, 32, 42, 255))
        guide = Image.alpha_composite(bg, rgba).convert("RGB")
        draw = ImageDraw.Draw(guide)
        stroke = max(4, round(min(w, h) * 0.006))
        for b in boxes:
            coords = b.get("box_2d") or []
            if len(coords) != 4:
                continue
            ymin, xmin, ymax, xmax = coords
            x0 = max(0, min(w - 1, int(round(xmin * w / 1000))))
            y0 = max(0, min(h - 1, int(round(ymin * h / 1000))))
            x1 = max(0, min(w - 1, int(round(xmax * w / 1000))))
            y1 = max(0, min(h - 1, int(round(ymax * h / 1000))))
            if x1 <= x0 or y1 <= y0:
                continue
            draw.rectangle([x0, y0, x1, y1], outline=(255, 24, 68), width=stroke)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        dest = UPLOAD_DIR / f"guide_{stamp}_{base_path.stem}.png"
        guide.save(dest, format="PNG")
        return dest


def _detect_objects(payload: dict[str, Any]) -> dict[str, Any]:
    """Detect prominent objects and return normalized [ymin, xmin, ymax, xmax] (0-1000) boxes."""
    _ensure_dirs()
    item = payload.get("image")
    if not item:
        raise ValueError("Missing 'image' payload for object detection.")
    img_path = _materialize_input(item, prefix="detect")
    b64, mime, (w, h) = nb3._encode_image_file(img_path)

    api_key = (payload.get("api_key") or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set in the environment and no API key was provided."
        )

    detect_model = (payload.get("model") or "gemini-4-hydrogen").strip()
    schema = {
        "type": "object",
        "properties": {
            "boxes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "box_2d": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "2D bounding box [ymin, xmin, ymax, xmax] normalized to 0-1000.",
                        },
                        "label": {
                            "type": "string",
                            "description": "Short descriptive label for the object or visual element.",
                        },
                    },
                    "required": ["box_2d", "label"],
                },
            }
        },
        "required": ["boxes"],
    }
    prompt = (
        "Detect all prominent distinct objects, subjects, parts, or text elements in this image. "
        "Return each item's 2D bounding box as [ymin, xmin, ymax, xmax] normalized to 0-1000 "
        "and a concise label."
    )

    from google import genai

    t0 = time.perf_counter()
    client = genai.Client(api_key=api_key)
    interaction = client.interactions.create(
        model=detect_model,
        input=[
            {"type": "text", "text": prompt},
            {"type": "image", "mime_type": mime, "data": b64},
        ],
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": schema,
        },
    )
    elapsed = round(time.perf_counter() - t0, 2)
    usage_info = _extract_usage_and_cost(interaction, model=detect_model, size=None, num_images=0)
    _record_billing_event(mode="detect", model=detect_model, size="-", usage_info=usage_info)
    raw_text = (getattr(interaction, "output_text", None) or "").strip()
    parsed = json.loads(raw_text) if raw_text else {"boxes": []}
    boxes = []
    for idx, b in enumerate(parsed.get("boxes") or []):
        coords = b.get("box_2d") or []
        if len(coords) == 4:
            ymin, xmin, ymax, xmax = [max(0, min(1000, int(v))) for v in coords]
            if ymax > ymin and xmax > xmin:
                boxes.append({
                    "id": f"obj_{idx}",
                    "box_2d": [ymin, xmin, ymax, xmax],
                    "label": str(b.get("label") or f"Objekt {idx + 1}"),
                })
    return {
        "ok": True,
        "boxes": boxes,
        "width": w,
        "height": h,
        "model": detect_model,
        "elapsed_sec": elapsed,
    }


def _image_meta(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "name": path.name,
        "url": _to_rel_url(path),
        "size_bytes": path.stat().st_size,
        "mime": mimetypes.guess_type(str(path))[0] or nb3._guess_mime(path),
        "is_svg": path.suffix.lower() == ".svg",
    }
    if not info["is_svg"]:
        try:
            with Image.open(path) as img:
                info["width"], info["height"] = img.size
        except Exception:
            pass
    else:
        info["mime"] = "image/svg+xml"
    return info


def _build_namespace(payload: dict[str, Any], input_paths: list[Path], mask_path: Path | None) -> argparse.Namespace:
    mode = payload["mode"]
    out_raw = (payload.get("out") or "").strip()
    if out_raw:
        out_path = Path(out_raw)
        if not out_path.is_absolute():
            out_path = OUT_ROOT / out_path
        out_arg: str | None = str(out_path)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_arg = str(OUT_ROOT / f"{mode}_{stamp}")

    single_input_modes = {"layers", "perceive"}
    input_val: Any
    if mode in single_input_modes:
        if not input_paths:
            raise ValueError(f"Mode '{mode}' requires an input image.")
        input_val = str(input_paths[0])
    else:
        input_val = [str(p) for p in input_paths] if input_paths else None

    if mode in {"edit", "upscale"} and not input_paths:
        raise ValueError(f"Mode '{mode}' requires at least one input image.")

    return argparse.Namespace(
        command=mode,
        model=(payload.get("model") or nb3.MODEL).strip(),
        timeout=int(payload.get("timeout") or 300),
        dry_run=bool(payload.get("dry_run", False)),
        prompt=(payload.get("prompt") or "").strip(),
        input=input_val,
        mask=str(mask_path) if mask_path else None,
        fit_mask=bool(payload.get("fit_mask", True)),
        aspect_ratio=(payload.get("aspect_ratio") or None) or None,
        size=payload.get("size") or ("4K" if mode == "upscale" else "2K"),
        background=(payload.get("background") or None) or None,
        mime=(payload.get("mime") or None) or None,
        thinking=payload.get("thinking") or ("high" if mode in {"layers", "perceive"} else "medium"),
        prev=(payload.get("prev") or None) or None,
        clean_alpha=bool(payload.get("clean_alpha", False)),
        count=int(payload.get("count") or 4),
        kind=payload.get("kind") or "segmentation",
        out=out_arg,
    )


def _extract_thoughts(interaction: Any) -> list[str]:
    thoughts: list[str] = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "thought":
            continue
        summary = getattr(step, "summary", None)
        if isinstance(summary, str) and summary.strip():
            thoughts.append(summary.strip())
        elif isinstance(summary, list):
            for item in summary:
                txt = getattr(item, "text", None) or (item.get("text") if isinstance(item, dict) else None)
                if txt and str(txt).strip():
                    thoughts.append(str(txt).strip())
    return thoughts


def _execute_run(payload: dict[str, Any]) -> dict[str, Any]:
    _ensure_dirs()
    mode = payload.get("mode", "")
    builders = {
        "generate": nb3._build_generate_kwargs,
        "edit": nb3._build_edit_kwargs,
        "svg": nb3._build_svg_kwargs,
        "layers": nb3._build_layers_kwargs,
        "upscale": nb3._build_upscale_kwargs,
        "perceive": nb3._build_perceive_kwargs,
    }
    if mode not in builders:
        raise ValueError(f"Unsupported mode: {mode!r}")

    if mode in {"generate", "edit", "svg"} and not (payload.get("prompt") or "").strip():
        raise ValueError("Please enter a prompt.")

    input_paths: list[Path] = []
    for idx, item in enumerate(payload.get("inputs") or []):
        input_paths.append(_materialize_input(item, prefix=f"in{idx}"))

    display_input_paths = list(input_paths)
    mask_path: Path | None = None
    restore_alpha_base: Path | None = None
    soft_boxes = payload.get("soft_mask_boxes") or []
    preserve_outside = bool(payload.get("preserve_outside", True))
    defringe_white = bool(payload.get("defringe_white", True))
    edge_bleed_flatten = bool(payload.get("edge_bleed_flatten", True))
    applied_steps: list[str] = []

    if mode == "edit" and soft_boxes and input_paths:
        # RGBA-native Soft-Mask: keep input_paths[0] as untouched original RGBA and
        # append a visual guide image with red boxes as reference Image 2.
        guide_path = _render_soft_mask_guide(input_paths[0], soft_boxes)
        input_paths = [input_paths[0], guide_path, *input_paths[1:]]
        applied_steps.append("Soft-Mask Box-Guide (RGBA-nativ)")
        labels = ", ".join(
            f"{b.get('label', 'Region')} ({b['box_2d']})"
            for b in soft_boxes
            if isinstance(b, dict) and b.get("box_2d")
        )
        user_prompt = (payload.get("prompt") or "").strip()
        payload = dict(payload)
        payload["prompt"] = (
            "Use Image 1 as the original base image. Image 2 shows the exact target region(s) "
            f"outlined with bright red bounding boxes ({labels}). "
            "Apply the edit ONLY inside those red-framed region(s) on Image 1. "
            "Do NOT draw red boxes in the output, keep everything outside the marked region(s) "
            "identical to Image 1, and preserve transparent background/alpha cleanly.\n\n"
            f"Edit instruction: {user_prompt}"
        )
    elif mode == "edit" and payload.get("mask"):
        mask_path = _materialize_input(payload["mask"], prefix="mask")
        if input_paths:
            orig_base = input_paths[0]
            flat_base, had_transparency = _flatten_alpha_to_rgb(
                orig_base, use_edge_bleed=edge_bleed_flatten
            )
            input_paths[0] = flat_base
            if had_transparency:
                applied_steps.append(
                    "RGB-Konvertierung (Edge-Bleed)" if edge_bleed_flatten else "RGB-Konvertierung (Weiß)"
                )
                restore_alpha_base = orig_base

    args = _build_namespace(payload, input_paths, mask_path)

    # Defaults matching nb3.py parser
    if mode == "generate" and not args.background:
        args.background = "auto"
    if mode in {"edit", "upscale"} and not args.mime:
        args.mime = "image/png"

    kwargs = builders[mode](args)
    if payload.get("show_thoughts") and isinstance(kwargs.get("generation_config"), dict):
        kwargs["generation_config"]["thinking_summaries"] = "auto"

    if args.dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "mode": mode,
            "payload": nb3._redacted_payload(kwargs),
        }

    api_key = (payload.get("api_key") or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set in the environment and no API key was provided."
        )

    from google import genai

    t0 = time.perf_counter()
    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta", "timeout": args.timeout * 1000},
    )
    interaction = client.interactions.create(**kwargs)
    elapsed = round(time.perf_counter() - t0, 2)

    images, texts = nb3._extract_outputs(interaction)
    thoughts = _extract_thoughts(interaction)
    usage_info = _extract_usage_and_cost(
        interaction, model=args.model, size=args.size, num_images=len(images)
    )
    _record_billing_event(mode=mode, model=args.model, size=args.size, usage_info=usage_info)
    interaction_id = getattr(interaction, "id", "unknown")

    if not images:
        return {
            "ok": False,
            "error": "No image outputs returned by the model.",
            "interaction_id": interaction_id,
            "texts": [t.strip() for t in texts if t.strip()],
            "elapsed_sec": elapsed,
        }

    saved_paths = nb3._save_outputs(
        images,
        args.out,
        mode=mode,
        clean_alpha=getattr(args, "clean_alpha", False),
    )

    if mode == "edit" and soft_boxes and display_input_paths:
        if preserve_outside:
            for saved_p in saved_paths:
                _composite_soft_boxes(saved_p, display_input_paths[0], soft_boxes, defringe=defringe_white)
            applied_steps.append("Original außerhalb Box geschützt")
            if defringe_white:
                applied_steps.append("White-Halo Defringe")
        elif defringe_white:
            for saved_p in saved_paths:
                _defringe_png_file(saved_p)
            applied_steps.append("White-Halo Defringe")
    elif restore_alpha_base and mask_path:
        if preserve_outside:
            for saved_p in saved_paths:
                _restore_alpha_outside_mask(saved_p, restore_alpha_base, mask_path, defringe=defringe_white)
            applied_steps.append("Original außerhalb Maske geschützt")
            if defringe_white:
                applied_steps.append("White-Halo Defringe")
        elif defringe_white:
            for saved_p in saved_paths:
                _defringe_png_file(saved_p)
            applied_steps.append("White-Halo Defringe")
    elif mode == "edit" and defringe_white:
        for saved_p in saved_paths:
            _defringe_png_file(saved_p)
        applied_steps.append("White-Halo Defringe")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    record: dict[str, Any] = {
        "id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "interaction_id": interaction_id,
        "elapsed_sec": elapsed,
        "params": {
            "model": args.model,
            "prompt": args.prompt,
            "size": args.size,
            "aspect_ratio": args.aspect_ratio,
            "background": args.background,
            "mime": args.mime,
            "thinking": args.thinking,
            "prev": args.prev,
            "clean_alpha": args.clean_alpha,
            "fit_mask": args.fit_mask,
            "preserve_outside": preserve_outside if mode == "edit" else None,
            "defringe_white": defringe_white if mode == "edit" else None,
            "edge_bleed_flatten": edge_bleed_flatten if mode == "edit" else None,
            "count": args.count if mode == "layers" else None,
            "kind": args.kind if mode == "perceive" else None,
        },
        "postprocess": applied_steps,
        "inputs": [_image_meta(p) for p in display_input_paths],
        "mask": _image_meta(mask_path) if mask_path else None,
        "outputs": [_image_meta(p) for p in saved_paths],
        "texts": [t.strip() for t in texts if t.strip()],
        "thoughts": thoughts,
        "usage": usage_info,
    }

    (HISTORY_DIR / f"{run_id}.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"ok": True, "dry_run": False, "run": record}


def _load_history(limit: int = 50) -> list[dict[str, Any]]:
    _ensure_dirs()
    records: list[dict[str, Any]] = []
    for meta_file in sorted(HISTORY_DIR.glob("*.json"), reverse=True)[:limit]:
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            records.append(data)
        except Exception:
            continue
    return records


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "NanoBanana3Studio/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        sys.stdout.write(f"[nb3-studio] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str | None = None) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        data = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.suffix.lower() == ".svg":
            ctype = "image/svg+xml; charset=utf-8"
        elif path.suffix.lower() == ".html":
            ctype = "text/html; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._send_file(STUDIO_HTML, "text/html; charset=utf-8")
            return

        if path == "/api/config":
            self._send_json(
                {
                    "model": nb3.MODEL,
                    "supported_ratios": nb3.SUPPORTED_RATIOS,
                    "perceive_presets": nb3.PERCEIVE_PRESETS,
                    "has_api_key": bool(os.environ.get("GEMINI_API_KEY")),
                    "out_dir": str(OUT_ROOT),
                }
            )
            return

        if path == "/api/history":
            self._send_json({"items": _load_history()})
            return

        if path == "/api/billing":
            self._send_json(_billing_summary())
            return

        if path.startswith("/files/"):
            try:
                file_path = _resolve_existing_file(path)
                self._send_file(file_path)
            except Exception as exc:
                self.send_error(HTTPStatus.NOT_FOUND, str(exc))
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path not in ("/api/run", "/api/detect", "/api/billing"):
            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON request: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        try:
            if parsed.path == "/api/billing":
                data = _load_billing()
                if payload.get("reset_events"):
                    data["events"] = []
                if "starting_credits_usd" in payload and payload["starting_credits_usd"] is not None:
                    data["starting_credits_usd"] = max(0.0, float(payload["starting_credits_usd"]))
                if payload.get("currency") in ("USD", "EUR"):
                    data["currency"] = payload["currency"]
                if "usd_to_eur" in payload and payload["usd_to_eur"]:
                    data["usd_to_eur"] = max(0.1, float(payload["usd_to_eur"]))
                _save_billing(data)
                self._send_json({"ok": True, "billing": _billing_summary()})
                return
            result = _detect_objects(payload) if parsed.path == "/api/detect" else _execute_run(payload)
            status = HTTPStatus.OK if result.get("ok") else HTTPStatus.BAD_REQUEST
            self._send_json(result, status=status)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.startswith("/api/history/"):
            run_id = parsed.path[len("/api/history/"):].strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
                self._send_json({"ok": False, "error": "Invalid run ID"}, HTTPStatus.BAD_REQUEST)
                return
            meta_file = HISTORY_DIR / f"{run_id}.json"
            if meta_file.is_file():
                meta_file.unlink()
            self._send_json({"ok": True})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")


def main() -> int:
    parser = argparse.ArgumentParser(description="Nano Banana 3 HTML Studio Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--open", action="store_true", help="Open browser automatically on start")
    args = parser.parse_args()

    _ensure_dirs()
    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Nano Banana 3 Studio running at {url}")
    print(f"Output directory: {OUT_ROOT}")
    print("Press Ctrl+C to stop.")

    if args.open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Nano Banana 3 Studio.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
