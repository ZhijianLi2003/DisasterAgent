# ChangeOS Building Damage Assessment

[ChangeOS](https://github.com/Z-Zheng/ChangeOS) compares pre-event and post-event images and returns a mask and one of four damage levels for each detected building.

## Setup

From the **DisasterAgent repository root**, create the environment and download the weights if you have not already done so.

```bash
export CONDA_ROOT="$(conda info --base)"
bash scripts/create_service_environment.sh changeos
bash scripts/download_weights.sh changeos
```

## Start the service

Run these commands from `disasteragent/tool/server/on_line/ChangeOS_tool/`.

```bash
export CONDA_ROOT="$(conda info --base)"
bash scripts/start_server.sh
```

The launcher activates `changeOS_tool` and starts the service at `http://127.0.0.1:8766`. Press **Ctrl+C** to stop it. The service selects a GPU or CPU automatically. Use `--device cpu` to force CPU inference, `--port` to change the port, or `--input-size` to override the model input size. Restart the service after editing [config.json](config.json).

Check the service from a second terminal.

```bash
curl -fsS http://127.0.0.1:8766/health
```

Open the [interactive API docs](http://127.0.0.1:8766/docs) to try requests. `GET /classes` lists the class labels and their numeric IDs.

## Prediction request

Send a JSON body to `POST /predict`. Use absolute paths to two co-registered images of the same area on the server. The images must have the same width and height. The service returns HTTP 422 if their dimensions differ.

```json
{
  "pre_image_path": "/absolute/path/to/pre.png",
  "post_image_path": "/absolute/path/to/post.png"
}
```

For example, replace the paths below with files on the server and run this command in a second terminal.

```bash
curl -fsS -X POST http://127.0.0.1:8766/predict \
  -H 'Content-Type: application/json' \
  -d '{"pre_image_path":"/absolute/path/to/pre.png","post_image_path":"/absolute/path/to/post.png"}'
```

## Response

The response contains `pre_image` and `post_image` (filenames), `image_size`, `num_buildings` and `buildings`. Each building has an `id`, a `damage_level` and a `mask`. Decode the mask using its compressed COCO RLE counts and the original `image_size` in `[height, width]` order.

| Level | Label |
| --- | --- |
| 1 | `no-damage` |
| 2 | `minor-damage` |
| 3 | `major-damage` |
| 4 | `destroyed` |

## Configuration and image size

The current [config.json](config.json) sets `input_size` to **512**. The service resizes each image to 512 × 512 for inference, then restores the building and damage maps to the original resolution using nearest-neighbor interpolation. For example, a pair of 1024 × 1024 images produces masks on the original 1024 × 1024 grid.

The service extracts individual buildings from the restored map, assigns a damage level by majority vote and encodes each mask as COCO RLE.

| Setting | Default | Purpose |
| --- | --- | --- |
| `input_size` | `512` | Side length for model inference. Must be a positive multiple of 32. |
| `min_building_area` | `100` | Minimum building area in pixels at the original resolution. |
| `erode_size` | `3` | Erosion kernel size in pixels at the original resolution. |
| `use_watershed` | `false` | Enables watershed segmentation when set to `true`. |
| `save_visualization` | `true` | Overlays damage levels on the original pre-event image and logs the saved file path. |

The service loads local weights from `weight/changeos_r101.pt`. Relative paths resolve from this tool directory. The default `cache_root` is `../../../../../cache/changeos_tool`. Overlays are saved under `cache/changeos_tool/visualizations/` in the repository with the pre-event filename stem and a unique ID.

## Files

```text
ChangeOS_tool/
├── __init__.py
├── config.json
├── requirements.txt
├── model/
│   ├── __init__.py
│   └── model.py
├── scripts/
│   ├── __init__.py
│   ├── predictor.py
│   ├── serve.py
│   └── start_server.sh
└── weight/
    └── changeos_r101.pt
```
