# ChangeMamba Building Damage Assessment

ChangeMamba compares pre-event and post-event images and returns the number of detected buildings, a damage level and a mask for each building.

## Setup

The building and road services share the `changemamba_tool` Conda environment. Run setup once for both services. They require an NVIDIA GPU, CUDA Toolkit 12.8 with `nvcc`, and `g++`.

From the **DisasterAgent repository root**, create the environment and download the weights if you have not already done so.

```bash
export CONDA_ROOT="$(conda info --base)"
bash scripts/create_service_environment.sh changemamba
bash scripts/download_weights.sh changemamba
```

## Start the service

Run these commands from `disasteragent/tool/server/on_line/ChangeMamba_tool/building_tool/`.

```bash
export CONDA_ROOT="$(conda info --base)"
bash scripts/start_server.sh
```

The launcher activates `changemamba_tool` and starts the service at `http://127.0.0.1:8767`. Press **Ctrl+C** to stop it. Restart the service after editing [config.json](config.json).

Check the service from a second terminal.

```bash
curl -fsS http://127.0.0.1:8767/health
```

Open the [interactive API docs](http://127.0.0.1:8767/docs) to try requests. `GET /classes` lists the class labels and their numeric IDs.

## Prediction request

Send a JSON body to `POST /predict`. Use absolute paths to two co-registered images of the same area on the server. The images must have the same width and height. The service returns HTTP 422 if their dimensions differ.

```json
{
  "pre_image_path": "/absolute/path/to/pre.png",
  "post_image_path": "/absolute/path/to/post.png"
}
```

Each dimension must be at least 32 pixels. The service preserves the original image dimensions.

## Response

The response contains `pre_image` and `post_image` (filenames), `image_size`, `num_buildings` and `buildings`. Each entry in `buildings` has an `id`, a `damage_level` and a `mask`. Decode the mask using its compressed COCO RLE counts and `image_size` in `[height, width]` order.

| Level | Label |
| --- | --- |
| 1 | `intact` |
| 2 | `damaged` |
| 3 | `destroyed` |

## Configuration

The service reads [config.json](config.json) from this tool directory. Relative paths resolve from the same directory.

- `checkpoint` points to `weight/building_weight.pth`.
- `min_region_area` defaults to 100 pixels. The service discards smaller regions.
- `use_watershed` defaults to `false`. The service uses connected components by default.
- `save_visualization` defaults to `true`. The service overlays damage levels on the pre-event image and logs the output path.
- `cache_root` defaults to `../../../../../../cache/changemamba_building_tool`. Overlays are saved under `cache/changemamba_building_tool/visualizations/` in the repository.

The most frequent non-background label determines the damage level for each region. If a region contains no labeled pixels, the service assigns level 1.

## Shared model and CUDA extension

Each service has its own `config.json`, `weight/` and `scripts/`. The local `model/model.py` imports the shared model. Keep both tool directories together with these sibling directories when moving the ChangeMamba package.

- [changedetection/](../changedetection/) contains the model, YAML configurations and weight-loading code.
- [interface/](../interface/) adapts the model for inference and supports older checkpoints.
- [kernels/selective_scan/](../kernels/selective_scan/) contains the CUDA extension source.

The environment installer reads both tools' `requirements.txt` files and builds the CUDA extension in a temporary directory using `setup_tool.py`. It targets the visible GPUs by default. Set `TORCH_CUDA_ARCH_LIST` before installation to select specific architectures.

If you change the GPU architecture or PyTorch version, stop both ChangeMamba services and rebuild the extension from the repository root with `bash scripts/create_service_environment.sh changemamba --repair`.
