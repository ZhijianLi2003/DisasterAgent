# DTR Disaster Type Recognition

DTRNetV2 uses DINOv3 features from pre-event and post-event images to predict the most likely disaster type among ten classes.

## Setup

From the **DisasterAgent repository root**, create the environment and download the weights if you have not already done so.

```bash
export CONDA_ROOT="$(conda info --base)"
bash scripts/create_service_environment.sh dtr
bash scripts/download_weights.sh dtr
```

## Start the service

Run these commands from `disasteragent/tool/server/on_line/DTR_tool/`.

```bash
export CONDA_ROOT="$(conda info --base)"
bash scripts/start_server.sh
```

The launcher activates `dtr_tool` and starts the service at `http://127.0.0.1:8765`. Press **Ctrl+C** to stop it. Restart the service after editing [config.json](config.json).

Check the service from a second terminal.

```bash
curl -fsS http://127.0.0.1:8765/health
```

Open the [interactive API docs](http://127.0.0.1:8765/docs) to try requests. `GET /classes` lists the class labels and their numeric IDs.

## Prediction request

Send a JSON body to `POST /predict`. Use absolute paths to two co-registered images of the same area on the server.

```json
{
  "pre_image_path": "/absolute/path/to/pre.png",
  "post_image_path": "/absolute/path/to/post.png"
}
```

## Response

The service returns the highest-scoring class, its zero-based index and its softmax probability. The example below shows a flood prediction with a confidence of 92%.

```json
{
  "disaster_type": "flood",
  "class_index": 4,
  "confidence": 0.92
}
```

`confidence` ranges from 0 to 1. The label and index follow the class order in [config.json](config.json).

## Configuration

Relative paths resolve from this tool directory, regardless of the working directory used to launch the service. Dependencies are listed in [requirements.txt](requirements.txt).

| Setting | Description |
| --- | --- |
| `dino_model_path` | Local DINOv3 model directory, defaulting to `weight/dinov3_L16`. |
| `checkpoint` | DTRNetV2 classifier weights, defaulting to `weight/DTR_tool_weight.pth`. |
| `cache_root` | Defaults to `../../../../../cache/dtr_tool`, which resolves to `cache/dtr_tool/` in the repository. |
| `classes` | Class indices and disaster labels. Keep the order used during training. |
