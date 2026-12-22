"""Overlay the final report's numbered STPG references on the source images."""

from __future__ import annotations

import colorsys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from disasteragent.STPG.utils import rle_decode


# First four mappable citations: red, green, blue, orange (RGB).
_COLORS = (
    (255, 0, 0), (0, 220, 0), (0, 0, 255), (255, 165, 0),
    (30, 234, 171), (255, 107, 173), (162, 237, 60), (201, 135, 255),
    (111, 155, 255), (255, 229, 119), (100, 246, 228),
)


def _color(number: int) -> tuple[int, int, int]:
    if number <= len(_COLORS):
        return _COLORS[number - 1]
    rgb = colorsys.hsv_to_rgb((number * 0.618034) % 1, 0.68, 1.0)
    return tuple(round(channel * 255) for channel in rgb)


def _cited_regions(stpg, chain, cited_claims):
    """Map report numbers to the STPG nodes explicitly cited in each phase."""
    regions = {"pre": {}, "post": {}}
    if chain is None or not cited_claims:
        return regions

    edges = {edge.id: edge for edge in stpg.evolution_edges.edges}
    for number, claim in cited_claims.items():
        claim_id = claim.get("id")
        if claim_id not in chain.claims or claim_id == "claim_disaster_type":
            continue
        for ref in chain.get_evidence_for_claim(claim_id):
            kind = ref.ref_type.value
            if kind in ("pre_region", "post_region"):
                phase = kind.split("_")[0]
                rid = ref.ref_id.removeprefix(phase + ":")
                regions[phase].setdefault(number, set()).add(rid)
            elif kind == "evolution_edge":
                edge = edges.get(ref.ref_id)
                if edge is None:
                    continue
                for phase, rid in (("pre", edge.pre_id), ("post", edge.post_id)):
                    if rid is not None:
                        regions[phase].setdefault(number, set()).add(rid)
    return regions


def _claim_mask(graph, ids, size, warn):
    """Union all linked polygons, retaining holes and disconnected components."""
    mask = None
    for rid in ids:
        region = graph.regions.get(rid)
        if region is None or not region.mask:
            continue
        try:
            part = rle_decode(region.mask)
            if part.shape != size[::-1]:
                part = cv2.resize(part, size, interpolation=cv2.INTER_NEAREST)
        except (KeyError, TypeError, ValueError, cv2.error) as exc:
            warn(f"Skipped invalid mask for {rid}: {exc}")
            continue
        if mask is None:
            mask = np.zeros(size[::-1], dtype=np.uint8)
        mask |= part
    return mask if mask is not None and mask.any() else None


def _legend(image, numbers, coverage, colors):
    """Place a compact citation key in the least occupied image corner."""
    height, width = coverage.shape
    scale = min(1.2, min(width, height) / 1024)
    if scale < 0.25:
        return
    labels = [f"[{n}]" for n in numbers]
    font = cv2.FONT_HERSHEY_SIMPLEX
    weight = max(1, round(2 * scale))
    sizes = [cv2.getTextSize(label, font, 0.65 * scale, weight)[0] for label in labels]
    pad = round(10 * scale)
    gap = round(5 * scale)
    w = sum(tw + 2 * pad + gap for tw, _ in sizes) + gap
    h = sizes[0][1] + 2 * (pad + gap)
    if w + 2 * pad > width:
        return
    corners = [(x, y) for y in (pad, height - pad - h) for x in (pad, width - pad - w)]
    x, y = min(corners, key=lambda p: coverage[p[1]:p[1]+h, p[0]:p[0]+w].sum())
    dark = (14, 22, 35)
    image[y:y+h, x:x+w] = dark
    x += gap
    for n, label, (tw, th) in zip(numbers, labels, sizes):
        color = colors[n]
        image[y+gap:y+h-gap, x:x+tw+2*pad] = color
        ink = (255, 255, 255) if color == (0, 0, 255) else (0, 0, 0)
        cv2.putText(image, label, (x+pad, y+gap+pad+th), font, 0.65*scale, ink, weight, cv2.LINE_AA)
        x += tw + 2 * pad + gap


def _render(image, masks, colors, shared):
    if not masks:
        return
    coverage = sum(masks.values())
    pixels = np.array(image)
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    width = max(1, round(min(coverage.shape) / 300))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1,) * 2)

    # A citation present in both views keeps its fill. Within a group, give
    # small regions priority so a larger region cannot hide them.
    order = sorted(masks, key=lambda n: (n not in shared, cv2.countNonZero(masks[n]), n))
    occupied = np.zeros(coverage.shape, dtype=bool)
    for number in order:
        mask = masks[number]
        inside = mask != 0
        visible = inside & ~occupied
        color = np.asarray(colors[number], dtype=np.float32)

        # Retain scene detail using luminance only, so the underlying photograph
        # cannot shift a citation's hue. Never blend two citation colors.
        if visible.any():
            # Anchor both views to the same midtone while preserving local contrast.
            tone = gray[visible].astype(np.float32)
            detail = np.clip(tone - np.median(tone), -80, 120)
            pixels[visible] = np.rint(0.55 * color + 0.45 * (84 + detail[:, None]))
        occupied |= inside

        # Keep the other citation visible as a solid outline on overlaps.
        edge = mask != cv2.erode(mask, kernel)
        if number in shared and np.any(inside & (coverage > 1)):
            inner = cv2.erode(mask, kernel, iterations=2)
            edge |= visible & (coverage > 1) & (inner == 0)
        pixels[edge] = colors[number]

    _legend(pixels, sorted(masks), coverage, colors)
    image.paste(Image.fromarray(pixels))


def save_visual_references(state, cited_claims: dict, output_dir: Path, warn) -> dict:
    """Export one PNG per available phase, leaving unreferenced scenes unmarked."""
    stpg = state["stpg"]
    regions = _cited_regions(stpg, state.get("evidence_chain"), cited_claims)
    folder = output_dir / "visual_reference"
    scenes = {}
    for phase, claims in regions.items():
        graph = getattr(stpg, f"{phase}_graph", None)
        key = f"{phase}_image_path"
        source = state.get(key) or getattr(stpg, key, None) or getattr(graph, "image_path", None)
        if not source:
            continue
        try:
            path = Path(source)
            if not path.is_absolute() and not path.is_file():
                path = output_dir / path
            with Image.open(path) as source_image:
                image = source_image.convert("RGB")
            masks = {}
            for number, ids in claims.items():
                mask = _claim_mask(graph, ids, image.size, warn)
                if mask is not None:
                    masks[number] = mask
            scenes[phase] = (image, masks)
        except (OSError, cv2.error) as exc:
            warn(f"Could not prepare {phase}-event visual reference: {exc}")

    # Allocate colors once for the pair. Unmapped citations do not consume a slot.
    numbers = sorted({n for _, masks in scenes.values() for n in masks})
    colors = {n: _color(rank) for rank, n in enumerate(numbers, 1)}
    shared = set(scenes["pre"][1]) & set(scenes["post"][1]) if len(scenes) == 2 else set()
    paths = {}
    for phase, (image, masks) in scenes.items():
        target = folder / f"visual_reference_{phase}.png"
        try:
            _render(image, masks, colors, shared)
            folder.mkdir(parents=True, exist_ok=True)
            image.save(target)
            paths[f"{phase}_image"] = str(target)
        except (OSError, cv2.error) as exc:
            warn(f"Could not export {phase}-event visual reference: {exc}")
    return paths
