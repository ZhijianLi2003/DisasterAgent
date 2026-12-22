<p align="center">
  <img src="assets/icon.png" alt="DisasterAgent" width="150"/>
</p>

<h1 align="center"><strong>DisasterAgent: An Evidence-Driven Agent for Verifiable Disaster Report Generation from Remote Sensing Imagery</strong></h1>

<p align="center">
  <strong><a href="https://zhijianli2003.github.io/">Zhijian Li</a></strong>
  &nbsp;&nbsp;&nbsp;
  <strong>Jiawei Song</strong>
  &nbsp;&nbsp;&nbsp;
  <strong>Chao Ren</strong>
  &nbsp;&nbsp;&nbsp;
  <strong>Yidan Zhang</strong>
  &nbsp;&nbsp;&nbsp;
  <strong>Peijin Wang</strong>
  &nbsp;&nbsp;&nbsp;
  <strong>Xian Sun</strong>
  &nbsp;&nbsp;&nbsp;
  <strong>Kun Fu</strong><br/>
  Aerospace Information Research Institute, Chinese Academy of Sciences<br/>
  University of Chinese Academy of Sciences<br/>
  Key Laboratory of Target Cognition and Application Technology
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2611.13776"><img src="https://img.shields.io/badge/Paper-Arxiv-red?style=flat-square&labelColor=555555" alt="Arxiv"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/warriorLZJ/DisasterAgent/tree/main"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Dataset-blue?style=flat-square&labelColor=555555" alt="Hugging Face Dataset&Model"></a>
  &nbsp;
  <a href="https://zhijianli2003.github.io/DisasterAgent/"><img src="https://img.shields.io/badge/Project-Homepage-brightgreen?style=flat-square&labelColor=555555&logo=googlechrome&logoColor=white" alt="Project Homepage"></a>
</p>

<p align="center">
  From remote sensing imagery to disaster reports with traceable evidence.
</p>

## 📢 News

- [2026-11] 🔥 Our paper is now available on arXiv. [Paper](https://arxiv.org/pdf/2611.13776)
- [2026-12] 🔥 The paper is accepted by IEEE TGRS 2026.
- [2026-12] 🔥 The source code and perception tool weights are now publicly available!


## 🎬 Video Demo

https://github.com/user-attachments/assets/d0795576-f231-47b1-8bfa-983ea77bedc0


## 📁 Project structure

```text
DisasterAgent/
├── data/                               # Test data directory
├── cache/                              # Service logs and runtime caches
├── disasteragent/
│   ├── main.py                         # Main application entry point
│   ├── terminal.py                     # Terminal user interface
│   ├── agent/                          # Perception-Augmentation-Generation workflow
│   ├── STPG/                           # Spatiotemporal Perception Graph Memory
│   ├── config/                         # Application configuration
│   ├── skills/                         # Skill configurations and prompts
│   ├── rag/                            # Retrieval service
│   └── tool/
│       ├── toolkit/                    # Tool registration, clients, and orchestration
│       └── server/
│           ├── on_line/                # online tool services
│           └── off_line/               # offline tool results
├── scripts/                            # some running script
├── output/                             # Generated reports and results
└── README.md
```

## 🛠️ Supported Perception Toolkit

| **Tool**               | **Perception Task**                   |                          **Online**                          |                         **Offline**                          |                          **GitHub**                          |
| :--------------------- | :------------------------------------ | :----------------------------------------------------------: | :----------------------------------------------------------: | :----------------------------------------------------------: |
| SAM3                   | Open-vocabulary segmentation          | [📦 Weights](https://www.modelscope.cn/models/facebook/sam3/blob/master/sam3.pt) | [📄 JSON](https://huggingface.co/datasets/warriorLZJ/DisasterAgent/blob/main/offline_tool_prediction/sam3_concept_segment.json) |    [Repository](https://github.com/facebookresearch/sam3)    |
| DTR (DINOv3)           | Disaster type recognition             | [📦 Weights](https://huggingface.co/datasets/warriorLZJ/DisasterAgent/blob/main/online_tool_weight/DTR_tool_weight.pth) | [📄 JSON](https://huggingface.co/datasets/warriorLZJ/DisasterAgent/blob/main/offline_tool_prediction/DINO_DTR.json) |   [Repository](https://github.com/facebookresearch/dinov3)   |
| ChangeOS               | Building damage assessment (4 levels) | [📦 Weights](https://huggingface.co/datasets/warriorLZJ/DisasterAgent/blob/main/online_tool_weight/changeos_r101.pt) | [📄 JSON](https://huggingface.co/datasets/warriorLZJ/DisasterAgent/blob/main/offline_tool_prediction/Changeos_Building_4level.json) |      [Repository](https://github.com/Z-Zheng/ChangeOS)       |
| ChangeMamba (Building) | Building damage assessment (3 levels) | [📦 Weights](https://huggingface.co/datasets/warriorLZJ/DisasterAgent/blob/main/online_tool_weight/building_weight.pth) | [📄 JSON](https://huggingface.co/datasets/warriorLZJ/DisasterAgent/blob/main/offline_tool_prediction/ChangeMamba_Building_3level.json) | [Repository](https://github.com/ChenHongruixuan/ChangeMamba) |
| ChangeMamba (Road)     | Road damage assessment                | [📦 Weights](https://huggingface.co/datasets/warriorLZJ/DisasterAgent/blob/main/online_tool_weight/road_weight.pth) | [📄 JSON](https://huggingface.co/datasets/warriorLZJ/DisasterAgent/blob/main/offline_tool_prediction/ChangeMamba_Road.json) | [Repository](https://github.com/ChenHongruixuan/ChangeMamba) |


## 🚀 Quick Start

Generate a disaster report from a pre-event and post-event image pair using either **offline** or **online** perception. Both modes require an OpenAI-compatible vision-language model (VLM) that accepts images.

### 1. Install DisasterAgent

```bash
git clone https://github.com/ZhijianLi2003/DisasterAgent.git
cd DisasterAgent

conda create -n disasteragent python=3.10 -y
conda activate disasteragent
python -m pip install -r disasteragent/requirements.txt
```

### 2. Choose a perception mode

Expand **one** option below and run its commands from the repository root.

<details open>
<summary><strong>Option A. Download offline predictions</strong> (Recommended for a quick start.)</summary>


**Supported images:** Only images from `DisasterM3_Bench` or `RSCC_Bench`.

**GPU:** No local GPU or perception services are required.

Keep `settings.tool_mode = "offline"` in `scripts/test.py` . 

Download the five [prediction files](https://huggingface.co/datasets/warriorLZJ/DisasterAgent/tree/main/offline_tool_prediction) (about 250 MB). 

```bash
base_url="https://huggingface.co/datasets/warriorLZJ/DisasterAgent/resolve/main/offline_tool_prediction"
dest="disasteragent/tool/server/off_line"
mkdir -p "$dest"

for file in sam3_concept_segment.json DINO_DTR.json Changeos_Building_4level.json \
            ChangeMamba_Building_3level.json ChangeMamba_Road.json; do
    curl -fL --retry 3 "$base_url/$file" -o "$dest/$file" || break
done
```

</details>

<details>
<summary><strong>Option B. Deploy the online perception tools</strong> (any image pair)</summary>


**Supported images:** Any pre-event and post-event image pair, including your own imagery. 

**GPU:** An NVIDIA GPU with at least 32 GB of VRAM is recommended for deploying all five perception tools and the RAG service.

**Set the Conda installation path**

Run `conda info --base` to find your Conda installation directory. Set `CONDA_ROOT` to that directory in the terminal you will use to install and manage the services.

```bash
export CONDA_ROOT="$(conda info --base)"
```

To use a different installation, replace the example path below with its base directory and run this command instead.

```bash
export CONDA_ROOT="/path/to/miniconda3"
```

The installer creates five environments under `$CONDA_ROOT/envs/`. 

**Download weights and start the services**

The downloader places [SAM3](https://www.modelscope.cn/models/facebook/sam3), [DINOv3 ViT-L/16](https://www.modelscope.cn/models/facebook/dinov3-vitl16-pretrain-sat493m), [Qwen3-VL-Embedding-2B](https://www.modelscope.cn/models/Qwen/Qwen3-VL-Embedding-2B), and the [DisasterAgent checkpoints](https://huggingface.co/datasets/warriorLZJ/DisasterAgent/tree/main/online_tool_weight) in their service directories(`disasteragent/tool/server/on_line/`). Run the following commands from the repository root. The launcher starts all five perception services before starting RAG.

```bash
bash scripts/download_weights.sh
bash scripts/create_service_environment.sh all
bash scripts/agent_services.sh start
bash scripts/agent_services.sh status
```

Once the perception services show `READY`, set `settings.tool_mode = "online"` in `scripts/test.py`. 

Keep the services running through Step 4. After generating your report, stop them with `bash scripts/agent_services.sh stop`.

</details>

### 3. Configure the VLM

Replace the example URL and model ID with your provider’s API base URL and model ID. Enter the API key at the hidden prompt. Keep the same terminal open for the next step.

```bash
export VLM_BASE_URL="https://your-endpoint.example/v1"
export VLM_MODEL="XXXXXXX"
read -rsp "VLM API key: " DASHSCOPE_API_KEY
echo
export DASHSCOPE_API_KEY
```

### 4. Generate report

Run the example from the repository root.

```bash
python scripts/test.py
```

Open **`output/result/<task_id>/final_report.txt`** to read the report.
> If the local RAG service is unavailable, DisasterAgent skips historical case retrieval and continues with image-based evidence. The evidence stage may show `PARTIAL`.


## 🖼️ Output Example

### 1. Example1 [From DisasterM3]:

<table>
  <tr>
    <td colspan="4">
      <strong>Query:</strong> Generate a comprehensive disaster report, including disaster description and recovery advice.
    </td>
  </tr>
  <tr>
    <td width="25%" align="center" valign="top">
      <strong>Pre-disaster</strong><br>Original<br>
      <a href="data/beriut_explosion_pre_7.png">
        <img src="data/beriut_explosion_pre_7.png" width="100%" alt="Coastal warehouses and roads before the explosion.">
      </a>
    </td>
    <td width="25%" align="center" valign="top">
      <strong>Post-disaster</strong><br>Original<br>
      <a href="data/beriut_explosion_post_7.png">
        <img src="data/beriut_explosion_post_7.png" width="100%" alt="The same coastal area after the explosion, with damage to the warehouse at the right edge.">
      </a>
    </td>
    <td width="25%" align="center" valign="top">
      <strong>Pre-disaster</strong><br>Overlay<br>
      <a href="output/result/task_example1/visual_reference/visual_reference_pre.png">
        <img src="output/result/task_example1/visual_reference/visual_reference_pre.png" width="100%" alt="Before the explosion, a warehouse stands at the right edge of the coastal industrial area. Colored overlays mark buildings, roads, and water.">
      </a>
    </td>
    <td width="25%" align="center" valign="top">
      <strong>Post-disaster</strong><br>Overlay<br>
      <a href="output/result/task_example1/visual_reference/visual_reference_post.png">
        <img src="output/result/task_example1/visual_reference/visual_reference_post.png" width="100%" alt="After the explosion, the warehouse marked in red is damaged. The buildings marked in green and the roads marked in blue remain intact.">
      </a>
    </td>
  </tr>
  <tr>
    <td colspan="4">
      <p><strong>Disaster type:</strong> Explosion&nbsp;<sup><a href="#example1-ref-1">[1]</a></sup></p>
      <p><strong>Buildings:</strong> Several buildings, particularly large warehouse structures on the right side, were destroyed or severely damaged by the explosion.&nbsp;<sup><a href="#example1-ref-2">[2]</a></sup> However, the majority of other industrial and commercial buildings in the vicinity remained intact.&nbsp;<sup><a href="#example1-ref-3">[3]</a></sup></p>
      <p><strong>Roads:</strong> All observed roads in the vicinity remained intact following the explosion, with no visible blockages, surface deformation, or structural damage detected.&nbsp;<sup><a href="#example1-ref-4">[4]</a></sup></p>
      <p><strong>Vegetation:</strong> Sparse vegetation patches within the industrial zone show no discernible changes in spectral characteristics or spatial extent.</p>
      <p><strong>Water bodies:</strong> The water bodies along the coastline and the inland basin showed no visible changes due to the explosion.&nbsp;<sup><a href="#example1-ref-5">[5]</a></sup></p>
      <p><strong>Agriculture:</strong> No managed agricultural fields are identified within the image area; the land use is primarily industrial and vacant.</p>
      <p><strong>Conclusion:</strong> The explosion caused localized destruction to specific industrial buildings while leaving the road network, water bodies, and surrounding infrastructure largely unaffected.</p>
      <details>
        <summary><strong>Recovery Advice</strong></summary>
        <p><strong>Immediate recovery:</strong> Immediate recovery must prioritize the safe clearance of debris from destroyed warehouse structures and stabilization of adjacent damaged buildings to prevent collapse. While road networks remain intact, localized safety inspections are essential to ensure underground utilities were not compromised by the blast.</p>
        <p><strong>Long-term recovery:</strong> Long-term strategies should focus on reconstructing industrial facilities using explosion-resistant materials and implementing stricter zoning regulations for hazardous storage. Enhancing emergency response protocols and conducting structural integrity assessments will mitigate future risks and restore economic functionality to the zone.</p>
      </details>
    </td>
  </tr>
  <tr>
    <td colspan="4">
      <p><strong>Evidence References</strong></p>
      <a name="example1-ref-1"></a><strong>[1]</strong> The type of disaster that occurred in this area is: explosion.<br>
      <a name="example1-ref-2"></a><strong>[2]</strong> Several buildings were destroyed by the explosion.<br>
      <a name="example1-ref-3"></a><strong>[3]</strong> The majority of buildings in the affected area remained intact after the explosion.<br>
      <a name="example1-ref-4"></a><strong>[4]</strong> All observed roads in the vicinity remained intact following the explosion.<br>
      <a name="example1-ref-5"></a><strong>[5]</strong> Water bodies in the area showed no visible changes due to the explosion.
    </td>
  </tr>
</table>

### 2. Example2 [From RSCC]:

<table>
  <tr>
    <td colspan="4">
      <strong>Query:</strong> Describe the disaster change on this area.
    </td>
  </tr>
  <tr>
    <td width="25%" align="center" valign="top">
      <strong>Pre-disaster</strong><br>Original<br>
      <a href="data/nepal-flooding_00000002_pre_disaster_part2.png">
        <img src="data/nepal-flooding_00000002_pre_disaster_part2.png" width="100%" alt="A river beside farmland and a cluster of buildings in Nepal before the flood.">
      </a>
    </td>
    <td width="25%" align="center" valign="top">
      <strong>Post-disaster</strong><br>Original<br>
      <a href="data/nepal-flooding_00000002_post_disaster_part2.png">
        <img src="data/nepal-flooding_00000002_post_disaster_part2.png" width="100%" alt="The river has widened and floodwater covers nearby farmland.">
      </a>
    </td>
    <td width="25%" align="center" valign="top">
      <strong>Pre-disaster</strong><br>Overlay<br>
      <a href="output/result/task_example2/visual_reference/visual_reference_pre.png">
        <img src="output/result/task_example2/visual_reference/visual_reference_pre.png" width="100%" alt="Before the flood, the river runs along the right side in green. Farmland is marked in blue on the left, with seven buildings in red above it.">
      </a>
    </td>
    <td width="25%" align="center" valign="top">
      <strong>Post-disaster</strong><br>Overlay<br>
      <a href="output/result/task_example2/visual_reference/visual_reference_post.png">
        <img src="output/result/task_example2/visual_reference/visual_reference_post.png" width="100%" alt="After the flood, the widened river is marked in green and inundated farmland in blue. The same seven buildings are outlined in red.">
      </a>
    </td>
  </tr>
  <tr>
    <td colspan="4">
      A severe flood has caused the river to expand significantly, inundating adjacent farmland and transforming it into a vast body of water&nbsp;<sup><a href="#example2-ref-1">[1]</a><a href="#example2-ref-3">[3]</a><a href="#example2-ref-4">[4]</a></sup>. While seven buildings sustained minor damage, no structures were completely destroyed or heavily damaged&nbsp;<sup><a href="#example2-ref-2">[2]</a></sup>. The rising waters have submerged large sections of the landscape, leaving only elevated vegetation and rooftops visible above the murky surface.
    </td>
  </tr>
  <tr>
    <td colspan="4">
      <p><strong>Evidence References</strong></p>
      <a name="example2-ref-1"></a><strong>[1]</strong> The type of disaster that occurred in this area is: flood.<br>
      <a name="example2-ref-2"></a><strong>[2]</strong> Building damage: 0 no-damage, 7 minor-damage, 0 major-damage, 0 destroyed.<br>
      <a name="example2-ref-3"></a><strong>[3]</strong> A water body expanded significantly, increasing its area by a factor of approximately 3.3.<br>
      <a name="example2-ref-4"></a><strong>[4]</strong> An area previously identified as farmland was inundated and transformed into a water body.
    </td>
  </tr>
</table>

## 🤝 Acknowledgments

We are grateful for the excellent work shared in the following open-source repositories.

- [DisasterM3](https://github.com/Junjue-Wang/DisasterM3)
- [RSCC](https://github.com/Bili-Sakura/RSCC)
- [ChangeMamba](https://github.com/ChenHongruixuan/ChangeMamba)
- [ChangeOS](https://github.com/Z-Zheng/ChangeOS) 
- [SAM3](https://github.com/facebookresearch/sam3)
- [DINOv3](https://github.com/facebookresearch/dinov3)

## 📖 Citation

```bibtex
@article{li2026disasteragent,
  title         = {{DisasterAgent}: An Evidence-Driven Agent for Verifiable Disaster Report Generation From Remote Sensing Imagery},
  author        = {Li, Zhijian and Song, Jiawei and Ren, Chao and Zhang, Yidan and Wang, Peijin and Sun, Xian and Fu, Kun},
  journal       = {arXiv preprint arXiv:2611.13776},
  year          = {2026}
}
```
