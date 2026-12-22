# SAM3 Open-Vocabulary Segmentation

SAM3 segments objects and land cover from text prompts. Send the pre-event and post-event images in separate requests. The service loads the local checkpoint once at startup and processes one request at a time.

## Setup

From the **DisasterAgent repository root**, create the environment and download the weights if you have not already done so.

```bash
export CONDA_ROOT="$(conda info --base)"
bash scripts/create_service_environment.sh sam3
bash scripts/download_weights.sh sam3
```

## Start the service

Run these commands from `disasteragent/tool/server/on_line/sam3_tool/`.

```bash
export CONDA_ROOT="$(conda info --base)"
bash scripts/start_server.sh
```

The launcher activates `sam3_tool` and starts the service at `http://127.0.0.1:8769`. Press **Ctrl+C** to stop it. Use `--host`, `--port`, `--device`, `--checkpoint` or `--bpe-path` to override the launch settings. Restart the service after editing [config.json](config.json).

Check the service from a second terminal.

```bash
curl -fsS http://127.0.0.1:8769/health
```

Open the [interactive API docs](http://127.0.0.1:8769/docs) to try requests. `GET /concepts` lists the 11 default concepts.

## Prediction request

Send a JSON body to `POST /predict` or its alias `POST /segment_by_path`.

```json
{
  "image_path": "/absolute/path/to/pre.png",
  "image_type": "pre",
  "concepts": ["building", "road"],
  "save_visualization": true
}
```

Only `image_path` is required. It must be an absolute path to an image the server can read.

| Optional field | Behavior |
| --- | --- |
| `image_type` | Labels the result as `pre` or `post` without changing inference. |
| `concepts` | Accepts a nonempty list of text prompts. Omit this field to use all configured concepts. |
| `confidence_threshold` | A value from 0 to 1 overrides both the full-image and tile thresholds. |
| `min_mask_area` | Minimum mask area in pixels. The default is 200. Set it to 0 to disable area filtering. |
| `save_visualization` | Defaults to `true`. Saves an overlay with a unique filename in `cache/sam3_tool/visualizations/`. |

## Response

The response contains `image`, `image_type`, `image_size`, `concepts`, `total_masks`, `visualization_path` and `processing_time` in seconds. Each entry in `concepts` groups the masks for one prompt.

```json
{
  "num_masks": 1,
  "masks": [
    {"box": [100, 200, 30, 40], "score": 0.9123, "mask": "<COCO RLE counts>"}
  ]
}
```

Each `box` uses `[x, y, width, height]`. To decode a mask, use the `mask` string as the COCO RLE `counts` and `image_size` as `size` in `[height, width]` order. A concept with no detections returns `num_masks: 0` and `masks: []`.

## Inference defaults

The full-image confidence threshold is **0.50**. When either dimension reaches 768 pixels and both dimensions are at least 2 pixels, SAM3 also processes four tiles at **0.45**. It suppresses duplicate tile boxes at an IoU threshold of 0.6 and filters tile detections covered by full-image detections at an IoA threshold of 0.7. Spatial perception and both building damage workflows share these defaults.

## Files and configuration

Relative paths in [config.json](config.json) resolve from this tool directory. The checkpoint is `weight/sam3/sam3.pt`. The default `cache_root` is `../../../../../cache/sam3_tool`, which resolves to `cache/sam3_tool/` in the repository. The service does not download weights at startup.

```text
sam3_tool/
├── sam3/                   # Upstream model code
├── scripts/
│   ├── predictor.py        # Segmentation, deduplication, RLE encoding and overlays
│   ├── serve.py            # FastAPI endpoints
│   └── start_server.sh     # Service launcher
├── __init__.py             # Configuration and runtime cache setup
├── config.json             # Checkpoint, BPE vocabulary, cache and default concepts
├── requirements.txt
└── README.md
```

See the [upstream SAM3 documentation](README_UPSTREAM.md) for model details.

**Compatibility note.** On Python 3.12, `pip check` may flag `decord==0.6.0` because its wheel filename uses the `py3-none` tag while the internal metadata declares `cp36-cp36m`. An import check alone does not verify model inference.
