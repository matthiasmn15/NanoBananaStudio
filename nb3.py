# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "google-genai>=3.8.0",
#   "pillow>=10.0.0",
# ]
# ///
"""Compact CLI tool for Nano Banana 3 (gemini-nano-banana-3) via Gemini Interactions API (v1beta).

Supports:
  - generate : Text-to-image (1K/2K/4K/8K, transparent PNG, references, multi-turn)
  - edit     : Image editing & hard mask-based editing (BASE_IMAGE + binary PNG MASK)
  - svg      : Layered SVG generation (svg_layering -> editable .svg + _preview.png)
  - layers   : Raster layer decomposition (3-6 registered full-canvas PNG layers)
  - upscale  : Direct image upscaling (2K/4K/8K, 1-14 images)
  - perceive : Dense visual perception maps (segmentation, depth, surface normals)

Requires GEMINI_API_KEY (Paid tier for gemini-nano-banana-3).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

MODEL = "gemini-nano-banana-3"
DEFAULT_OUT_DIR = Path("out") / "nb3"
SUPPORTED_RATIOS = [
    "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4",
    "9:16", "16:9", "21:9", "1:4", "4:1", "1:8", "8:1",
]
PERCEIVE_PRESETS = {
    "segmentation": (
        "Generate a pixel-aligned dense instance segmentation map of every distinct "
        "object in the image using distinct, flat, high-contrast RGB colors on a black "
        "background. Preserve exact geometry and alignment without cropping or recentering."
    ),
    "depth": (
        "Generate a pixel-aligned monocular metric depth map of this image rendered as "
        "a smooth grayscale image (brighter = closer, darker = farther). Preserve exact "
        "geometry and alignment without cropping or recentering."
    ),
    "normals": (
        "Generate a pixel-aligned 3D surface normals map of this image in standard "
        "tangent-space RGB encoding. Preserve exact geometry and alignment without "
        "cropping or recentering."
    ),
}


def _guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if mime in ("image/png", "image/jpeg", "image/webp", "image/gif"):
        return mime
    suffix = path.suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(suffix, "image/png")


def _encode_image_file(path: Path) -> tuple[str, str, tuple[int, int]]:
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as img:
        size = img.size
    return base64.b64encode(raw).decode("ascii"), _guess_mime(path), size


def _prepare_mask_png(mask_path: Path, target_size: tuple[int, int], fit_mask: bool) -> str:
    if not mask_path.is_file():
        raise FileNotFoundError(f"Mask image not found: {mask_path}")
    with Image.open(mask_path) as img:
        if img.size != target_size:
            if not fit_mask:
                raise ValueError(
                    f"Mask dimensions {img.size} do not match base image {target_size}. "
                    "Pass --fit-mask to resize automatically (nearest-neighbor)."
                )
            img = img.resize(target_size, Image.Resampling.NEAREST)
        gray = img.convert("L")
        buf = io.BytesIO()
        gray.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _nearest_aspect_ratio(size: tuple[int, int]) -> str:
    w, h = size
    target = w / h
    best = "1:1"
    best_diff = float("inf")
    for ratio in SUPPORTED_RATIOS:
        rw, rh = (int(x) for x in ratio.split(":"))
        diff = abs((rw / rh) - target)
        if diff < best_diff:
            best_diff = diff
            best = ratio
    return best


def _clean_sparse_alpha(png_bytes: bytes, threshold: int = 16) -> bytes:
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgba = img.convert("RGBA")
        r, g, b, a = rgba.split()
        a = a.point(lambda v: 0 if v < threshold else v)
        cleaned = Image.merge("RGBA", (r, g, b, a))
        buf = io.BytesIO()
        cleaned.save(buf, format="PNG")
        return buf.getvalue()


def _decode_media_data(data: Any) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return base64.b64decode(data)
    raise TypeError(f"Unsupported media data type: {type(data)!r}")


def _ext_for_mime(mime: str) -> str:
    m = (mime or "").lower()
    if "svg" in m:
        return ".svg"
    if "png" in m:
        return ".png"
    if "jpeg" in m or "jpg" in m:
        return ".jpg"
    if "webp" in m:
        return ".webp"
    return ".bin"


def _default_output_base(prefix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_OUT_DIR / f"{prefix}_{stamp}"


def _extract_outputs(interaction: Any) -> tuple[list[tuple[str, bytes]], list[str]]:
    images: list[tuple[str, bytes]] = []
    texts: list[str] = []

    steps = getattr(interaction, "steps", None) or []
    for step in steps:
        if getattr(step, "type", None) != "model_output":
            continue
        for item in getattr(step, "content", None) or []:
            item_type = getattr(item, "type", None)
            if item_type == "image" and getattr(item, "data", None):
                mime = getattr(item, "mime_type", None) or "image/png"
                images.append((mime, _decode_media_data(item.data)))
            elif item_type == "text" and getattr(item, "text", None):
                texts.append(item.text)

    if not images:
        out_img = getattr(interaction, "output_image", None)
        if out_img and getattr(out_img, "data", None):
            mime = getattr(out_img, "mime_type", None) or "image/png"
            images.append((mime, _decode_media_data(out_img.data)))

    if not texts:
        out_txt = getattr(interaction, "output_text", None)
        if out_txt:
            texts.append(out_txt)

    return images, texts


def _save_outputs(
    images: list[tuple[str, bytes]],
    out_arg: str | None,
    mode: str,
    clean_alpha: bool = False,
) -> list[Path]:
    base = Path(out_arg) if out_arg else _default_output_base(mode)
    if base.suffix:
        stem = base.with_suffix("")
    else:
        stem = base
    stem.parent.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    if mode == "svg":
        svg_idx = 0
        raster_idx = 0
        for mime, data in images:
            if "svg" in mime.lower():
                suffix = "" if svg_idx == 0 else f"_{svg_idx}"
                path = stem.with_name(f"{stem.name}{suffix}.svg")
                svg_idx += 1
            else:
                ext = _ext_for_mime(mime)
                suffix = "_preview" if raster_idx == 0 else f"_preview_{raster_idx}"
                path = stem.with_name(f"{stem.name}{suffix}{ext}")
                raster_idx += 1
            path.write_bytes(data)
            saved.append(path)
        return saved

    if mode == "layers":
        for idx, (mime, data) in enumerate(images):
            ext = _ext_for_mime(mime)
            if clean_alpha and idx > 0 and ext == ".png":
                data = _clean_sparse_alpha(data)
            path = stem.with_name(f"{stem.name}_layer_{idx:02d}{ext}")
            path.write_bytes(data)
            saved.append(path)
        return saved

    for idx, (mime, data) in enumerate(images):
        ext = _ext_for_mime(mime)
        if clean_alpha and ext == ".png":
            data = _clean_sparse_alpha(data)
        if len(images) == 1:
            path = stem.with_suffix(ext)
        else:
            path = stem.with_name(f"{stem.name}_{idx:02d}{ext}")
        path.write_bytes(data)
        saved.append(path)
    return saved


def _redacted_payload(kwargs: dict[str, Any]) -> dict[str, Any]:
    def _clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k == "data" and isinstance(v, str) and len(v) > 64:
                    out[k] = f"<base64:{len(v)} chars>"
                else:
                    out[k] = _clean(v)
            return out
        if isinstance(obj, list):
            return [_clean(x) for x in obj]
        return obj

    return _clean(kwargs)


def _run_interaction(
    kwargs: dict[str, Any],
    mode: str,
    out_arg: str | None,
    timeout_sec: int,
    dry_run: bool,
    clean_alpha: bool = False,
) -> int:
    if dry_run:
        print(json.dumps(_redacted_payload(kwargs), indent=2, ensure_ascii=False))
        return 0

    if not os.environ.get("GEMINI_API_KEY"):
        print("Error: GEMINI_API_KEY is not set in the environment.", file=sys.stderr)
        return 2

    from google import genai

    client = genai.Client(
        http_options={"api_version": "v1beta", "timeout": timeout_sec * 1000}
    )
    interaction = client.interactions.create(**kwargs)

    images, texts = _extract_outputs(interaction)
    if not images:
        print(f"Interaction ID: {getattr(interaction, 'id', 'unknown')}")
        print("Warning: No image outputs returned by the model.", file=sys.stderr)
        for t in texts:
            print(t)
        return 1

    saved = _save_outputs(images, out_arg, mode=mode, clean_alpha=clean_alpha)
    print(f"Interaction ID: {getattr(interaction, 'id', 'unknown')}")
    for path in saved:
        print(f"Saved: {path}")
    for t in texts:
        text_clean = t.strip()
        if text_clean:
            print(f"\nModel notes:\n{text_clean}")
    return 0


def _build_generate_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    if args.background == "transparent" and args.mime == "image/jpeg":
        raise ValueError("background='transparent' cannot be paired with mime='image/jpeg'.")

    content: list[dict[str, Any]] = []
    for ref in args.input or []:
        b64, mime, _ = _encode_image_file(Path(ref))
        content.append({"type": "image", "mime_type": mime, "data": b64})
    content.append({"type": "text", "text": args.prompt})

    resp_fmt: dict[str, Any] = {
        "type": "image",
        "image_size": args.size,
        "background": args.background,
    }
    if args.aspect_ratio:
        resp_fmt["aspect_ratio"] = args.aspect_ratio
    if args.mime:
        resp_fmt["mime_type"] = args.mime
    elif args.background == "transparent":
        resp_fmt["mime_type"] = "image/png"

    kwargs: dict[str, Any] = {
        "model": args.model,
        "input": content if len(content) > 1 else args.prompt,
        "response_modalities": ["text", "image"],
        "generation_config": {"thinking_level": args.thinking},
        "response_format": resp_fmt,
    }
    if args.prev:
        kwargs["previous_interaction_id"] = args.prev
    return kwargs


def _build_edit_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    if args.background == "transparent" and args.mime == "image/jpeg":
        raise ValueError("background='transparent' cannot be paired with mime='image/jpeg'.")

    content: list[dict[str, Any]] = []
    base_path = Path(args.input[0])
    base_b64, base_mime, base_size = _encode_image_file(base_path)

    base_part: dict[str, Any] = {
        "type": "image",
        "mime_type": base_mime,
        "data": base_b64,
    }
    if args.mask:
        base_part["annotations"] = [
            {"type": "image_metadata", "reference_type": "base_image"}
        ]
    content.append(base_part)

    if args.mask:
        mask_b64 = _prepare_mask_png(Path(args.mask), base_size, fit_mask=args.fit_mask)
        content.append(
            {
                "type": "image",
                "mime_type": "image/png",
                "data": mask_b64,
                "annotations": [{"type": "image_metadata", "reference_type": "mask"}],
            }
        )

    for extra in args.input[1:]:
        b64, mime, _ = _encode_image_file(Path(extra))
        content.append({"type": "image", "mime_type": mime, "data": b64})

    content.append({"type": "text", "text": args.prompt})

    resp_fmt: dict[str, Any] = {
        "type": "image",
        "image_size": args.size,
        "mime_type": args.mime or "image/png",
    }
    if args.background:
        resp_fmt["background"] = args.background
    if args.aspect_ratio:
        resp_fmt["aspect_ratio"] = args.aspect_ratio

    kwargs: dict[str, Any] = {
        "model": args.model,
        "input": content,
        "response_modalities": ["text", "image"],
        "generation_config": {"thinking_level": args.thinking},
        "response_format": resp_fmt,
    }
    if args.prev:
        kwargs["previous_interaction_id"] = args.prev
    return kwargs


def _build_svg_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    if args.thinking == "minimal":
        raise ValueError("svg_layering supports thinking levels 'medium' or 'high' only.")

    content: list[dict[str, Any]] = []
    for ref in args.input or []:
        b64, mime, _ = _encode_image_file(Path(ref))
        content.append({"type": "image", "mime_type": mime, "data": b64})
    content.append({"type": "text", "text": args.prompt})

    resp_fmt: dict[str, Any] = {"type": "image", "image_size": args.size}
    if args.aspect_ratio:
        resp_fmt["aspect_ratio"] = args.aspect_ratio

    return {
        "model": args.model,
        "input": content if len(content) > 1 else args.prompt,
        "response_modalities": ["text", "image"],
        "generation_config": {
            "image_config": {"task": "svg_layering"},
            "thinking_level": args.thinking,
        },
        "response_format": resp_fmt,
    }


def _build_layers_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    b64, mime, img_size = _encode_image_file(Path(args.input))
    aspect_ratio = args.aspect_ratio or _nearest_aspect_ratio(img_size)

    default_prompt = (
        f"Decompose this image into {args.count} registered full-canvas layers: "
        "Layer 0 must be the clean, fully inpainted opaque background; "
        "Layers 1+ must be separate foreground objects, graphics, or text elements "
        "on transparent backgrounds. Do not crop, scale, or recenter any layer."
    )
    prompt = args.prompt or default_prompt
    if "recenter" not in prompt.lower() and "crop" not in prompt.lower():
        prompt += " Keep exact full-canvas registration; do not crop or recenter any layer."

    return {
        "model": args.model,
        "input": [
            {"type": "image", "mime_type": mime, "data": b64},
            {"type": "text", "text": prompt},
        ],
        "response_modalities": ["text", "image"],
        "generation_config": {"thinking_level": args.thinking},
        "response_format": {
            "type": "image",
            "background": "auto",
            "mime_type": "image/png",
            "aspect_ratio": aspect_ratio,
            "image_size": args.size,
        },
    }


def _build_upscale_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    for path_str in args.input:
        b64, mime, img_size = _encode_image_file(Path(path_str))
        if args.size == "8K" and max(img_size) < 1600:
            print(
                f"Warning: {path_str} is {img_size[0]}x{img_size[1]}; "
                "8K upscale requires a >= 2K source image.",
                file=sys.stderr,
            )
        content.append({"type": "image", "mime_type": mime, "data": b64})

    return {
        "model": args.model,
        "input": content,
        "response_modalities": ["image"],
        "generation_config": {"image_config": {"task": "upscale"}},
        "response_format": {
            "type": "image",
            "image_size": args.size,
            "mime_type": args.mime,
        },
    }


def _build_perceive_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    b64, mime, img_size = _encode_image_file(Path(args.input))
    aspect_ratio = args.aspect_ratio or _nearest_aspect_ratio(img_size)
    prompt = args.prompt or PERCEIVE_PRESETS[args.kind]

    return {
        "model": args.model,
        "input": [
            {"type": "image", "mime_type": mime, "data": b64},
            {"type": "text", "text": prompt},
        ],
        "response_modalities": ["text", "image"],
        "generation_config": {"thinking_level": args.thinking},
        "response_format": {
            "type": "image",
            "mime_type": "image/png",
            "aspect_ratio": aspect_ratio,
            "image_size": args.size,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nb3",
        description="Compact Nano Banana 3 CLI (SVG layering, layer decomposition, masks, transparency, upscale).",
    )
    parser.add_argument("--model", default=MODEL, help=f"Model ID (default: {MODEL})")
    parser.add_argument("--timeout", type=int, default=300, help="HTTP timeout in seconds (default: 300)")
    parser.add_argument("--dry-run", action="store_true", help="Print redacted API request JSON without calling the API")

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. generate
    p_gen = sub.add_parser("generate", aliases=["gen"], help="Generate an image (supports transparency, 8K, refs, multi-turn)")
    p_gen.add_argument("prompt", help="Text prompt")
    p_gen.add_argument("-i", "--input", action="append", help="Optional reference image path (repeatable, up to 14)")
    p_gen.add_argument("-a", "--aspect-ratio", choices=SUPPORTED_RATIOS, help="Output aspect ratio")
    p_gen.add_argument("-s", "--size", choices=["1K", "2K", "4K", "8K"], default="2K", help="Resolution (default: 2K)")
    p_gen.add_argument("-b", "--background", choices=["auto", "transparent", "opaque"], default="auto")
    p_gen.add_argument("--mime", choices=["image/png", "image/jpeg"], help="Output MIME type")
    p_gen.add_argument("--thinking", choices=["minimal", "medium", "high"], default="medium")
    p_gen.add_argument("--prev", help="previous_interaction_id for multi-turn editing")
    p_gen.add_argument("--clean-alpha", action="store_true", help="Zero out sparse alpha pixels (< 16) on PNG outputs")
    p_gen.add_argument("-o", "--out", help="Output file path or stem (default: out/nb3/generate_<ts>)")

    # 2. edit
    p_edit = sub.add_parser("edit", help="Edit image(s), optionally constrained by a hard binary PNG mask")
    p_edit.add_argument("prompt", help="Edit instruction")
    p_edit.add_argument("-i", "--input", action="append", required=True, help="Base image first, then optional reference images")
    p_edit.add_argument("--mask", help="Binary PNG mask (white > 127 edits, black stays preserved)")
    p_edit.add_argument("--fit-mask", action="store_true", help="Auto-resize mask to match base image dimensions")
    p_edit.add_argument("-a", "--aspect-ratio", choices=SUPPORTED_RATIOS, help="Optional output aspect ratio")
    p_edit.add_argument("-s", "--size", choices=["1K", "2K", "4K", "8K"], default="2K")
    p_edit.add_argument("-b", "--background", choices=["auto", "transparent", "opaque"])
    p_edit.add_argument("--mime", choices=["image/png", "image/jpeg"], default="image/png")
    p_edit.add_argument("--thinking", choices=["minimal", "medium", "high"], default="medium")
    p_edit.add_argument("--prev", help="previous_interaction_id for multi-turn editing")
    p_edit.add_argument("--clean-alpha", action="store_true", help="Zero out sparse alpha pixels (< 16) on PNG outputs")
    p_edit.add_argument("-o", "--out", help="Output file path or stem (default: out/nb3/edit_<ts>)")

    # 3. svg
    p_svg = sub.add_parser("svg", help="Generate editable layered SVG (svg_layering) + PNG preview")
    p_svg.add_argument("prompt", help="Prompt describing the graphic / diagram / poster")
    p_svg.add_argument("-i", "--input", action="append", help="Optional source/reference image(s)")
    p_svg.add_argument("-a", "--aspect-ratio", choices=SUPPORTED_RATIOS, help="Output aspect ratio")
    p_svg.add_argument("-s", "--size", choices=["1K", "2K", "4K"], default="2K")
    p_svg.add_argument("--thinking", choices=["medium", "high"], default="medium")
    p_svg.add_argument("-o", "--out", help="Output SVG path or stem (writes .svg + _preview.png)")

    # 4. layers
    p_lay = sub.add_parser("layers", help="Decompose a flat image into 3-6 registered full-canvas PNG layers")
    p_lay.add_argument("-i", "--input", required=True, help="Input image to decompose")
    p_lay.add_argument("-n", "--count", type=int, default=4, choices=[3, 4, 5, 6], help="Target layer count (3-6, default: 4)")
    p_lay.add_argument("-p", "--prompt", help="Optional custom layer breakdown instructions")
    p_lay.add_argument("-a", "--aspect-ratio", choices=SUPPORTED_RATIOS, help="Override detected aspect ratio")
    p_lay.add_argument("-s", "--size", choices=["1K", "2K", "4K"], default="2K")
    p_lay.add_argument("--thinking", choices=["minimal", "medium", "high"], default="high")
    p_lay.add_argument("--clean-alpha", action="store_true", help="Zero out sparse alpha pixels (< 16) on foreground layers")
    p_lay.add_argument("-o", "--out", help="Output stem (writes <stem>_layer_00.png, _layer_01.png, ...)")

    # 5. upscale
    p_up = sub.add_parser("upscale", help="Directly upscale 1-14 images to 2K, 4K, or 8K")
    p_up.add_argument("-i", "--input", action="append", required=True, help="Input image(s) to upscale")
    p_up.add_argument("-s", "--size", choices=["2K", "4K", "8K"], default="4K")
    p_up.add_argument("--mime", choices=["image/png", "image/jpeg"], default="image/png")
    p_up.add_argument("-o", "--out", help="Output file path or stem")

    # 6. perceive
    p_per = sub.add_parser("perceive", help="Generate dense visual perception maps (segmentation, depth, normals)")
    p_per.add_argument("-i", "--input", required=True, help="Input image")
    p_per.add_argument("-k", "--kind", choices=list(PERCEIVE_PRESETS.keys()), default="segmentation")
    p_per.add_argument("-p", "--prompt", help="Optional custom perception prompt (overrides preset)")
    p_per.add_argument("-a", "--aspect-ratio", choices=SUPPORTED_RATIOS, help="Override detected aspect ratio")
    p_per.add_argument("-s", "--size", choices=["1K", "2K", "4K"], default="2K")
    p_per.add_argument("--thinking", choices=["minimal", "medium", "high"], default="high")
    p_per.add_argument("-o", "--out", help="Output PNG path or stem")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cmd = "generate" if args.command == "gen" else args.command
    builders = {
        "generate": _build_generate_kwargs,
        "edit": _build_edit_kwargs,
        "svg": _build_svg_kwargs,
        "layers": _build_layers_kwargs,
        "upscale": _build_upscale_kwargs,
        "perceive": _build_perceive_kwargs,
    }
    try:
        kwargs = builders[cmd](args)
        return _run_interaction(
            kwargs=kwargs,
            mode=cmd,
            out_arg=args.out,
            timeout_sec=args.timeout,
            dry_run=args.dry_run,
            clean_alpha=getattr(args, "clean_alpha", False),
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
