"""HTTP adapters for the independently deployed perception services."""
import json
import math
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from disasteragent.tool.toolkit.config import ONLINE_REQUEST_CONFIG


class OnlineToolError(RuntimeError):
    """An online service is unavailable or returned incompatible data."""


def _request_json(url, timeout, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=data, headers={
        "Accept": "application/json", "Content-Type": "application/json",
    })
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:2000]
        raise OnlineToolError(f"{request.get_method()} {url}: HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise OnlineToolError(f"{request.get_method()} {url} failed: {exc}") from exc
    except (ValueError, UnicodeError) as exc:
        raise OnlineToolError(f"{url} returned invalid JSON") from exc
    if not isinstance(result, dict):
        raise OnlineToolError(f"{url} must return a JSON object")
    return result


def predict(service, payload):
    """Request once; a service failure never falls back to offline records."""
    url = service["base_url"].rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment:
        raise ValueError(f"Invalid online service base_url: {url}")
    timeout = service.get("timeout", ONLINE_REQUEST_CONFIG["timeout"])
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Online request timeout must be a positive finite number")
    if service.get("check_health", ONLINE_REQUEST_CONFIG["check_health"]):
        health = _request_json(url + "/health", timeout)
        if health.get("status") != "ready":
            raise OnlineToolError(f"{url} is not ready: status={health.get('status')!r}")
    # Call arguments take precedence over configurable optional model parameters.
    payload = {**service.get("request_options", {}), **payload}
    return _request_json(url + "/predict", timeout, payload)


def _image_path(value):
    # Relative paths are resolved on the agent host; absolute paths can be shared with services.
    return str(Path(value).expanduser().resolve())


def _image_size(record):
    size = record.get("image_size")
    if not isinstance(size, list) or len(size) != 2 or any(type(x) is not int or x <= 0 for x in size):
        raise OnlineToolError("Service returned invalid image_size; expected [height, width]")
    return size


def require_same_image_size(*records):
    sizes = [_image_size(record) for record in records]
    if any(size != sizes[0] for size in sizes[1:]):
        raise OnlineToolError(f"SAM3 and damage masks must use the same original image_size: {sizes}")


def _regions(record, key, count_key):
    regions = record.get(key)
    count = record.get(count_key)
    if not isinstance(regions, list) or type(count) is not int or count < 0 or count != len(regions):
        raise OnlineToolError(f"Service returned inconsistent {key}/{count_key}")
    for region in regions:
        if not isinstance(region, dict) or not isinstance(region.get("mask"), str) or not region["mask"]:
            raise OnlineToolError(f"Service returned an invalid RLE mask in {key}")
    return regions


def sam3_predict(service, image_path, phase, concepts=None, *,
                 confidence_threshold=None, min_mask_area=None):
    if phase not in ("pre", "post"):
        raise ValueError("SAM3 phase must be 'pre' or 'post'")
    payload = {
        "image_path": _image_path(image_path), "image_type": phase, "concepts": concepts,
    }
    if confidence_threshold is not None:
        payload["confidence_threshold"] = confidence_threshold
    if min_mask_area is not None:
        payload["min_mask_area"] = min_mask_area
    result = predict(service, payload)
    _image_size(result)
    if result.get("image_type") != phase or not isinstance(result.get("concepts"), dict):
        raise OnlineToolError("SAM3 returned incompatible image_type/concepts")
    for category in result["concepts"].values():
        if not isinstance(category, dict):
            raise OnlineToolError("SAM3 returned invalid concept data")
        for mask in _regions(category, "masks", "num_masks"):
            box, score = mask.get("box"), mask.get("score")
            if (not isinstance(box, list) or len(box) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
                    or type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1):
                raise OnlineToolError("SAM3 returned an invalid box/score")
    return result


def damage_predict(service, pre_image_path, post_image_path, kind, max_level):
    result = predict(service, {
        "pre_image_path": _image_path(pre_image_path),
        "post_image_path": _image_path(post_image_path),
    })
    _image_size(result)
    for region in _regions(result, kind, "num_" + kind):
        level = region.get("damage_level")
        if type(level) is not int or not 1 <= level <= max_level:
            raise OnlineToolError(f"Service returned invalid damage_level: {level!r}")
    return result


def disaster_predict(service, pre_image_path, post_image_path):
    result = predict(service, {
        "pre_image_path": _image_path(pre_image_path),
        "post_image_path": _image_path(post_image_path),
    })
    disaster_type, confidence = result.get("disaster_type"), result.get("confidence")
    if (not isinstance(disaster_type, str) or not disaster_type.strip()
            or type(confidence) not in (int, float) or not math.isfinite(confidence)
            or not 0 <= confidence <= 1):
        raise OnlineToolError("DTR returned invalid disaster_type/confidence")
    return result
