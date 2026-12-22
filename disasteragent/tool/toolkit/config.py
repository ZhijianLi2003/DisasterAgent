"""Configure tool constructors for offline and online use.

TOOL_CONFIGS maps each perception tool name to its constructor arguments.
For example, create the spatial perception tool with its configured defaults:

    from disasteragent.tool.toolkit.config import TOOL_CONFIGS
    from disasteragent.tool.toolkit.tool_register import ToolRegistry

    name = "spatial_perception"
    tool = ToolRegistry.create(name, **TOOL_CONFIGS[name])
"""
from pathlib import Path


# ==================== Base paths ====================
TOOL_ROOT = Path(__file__).resolve().parent.parent  # The tool/ directory
OFFLINE_DATA_DIR = TOOL_ROOT / "server" / "off_line"  # Directory for precomputed results


# ==================== Offline data files ====================
OFFLINE_DATA_PATHS = {
    "sam3_segment":         OFFLINE_DATA_DIR / "sam3_concept_segment.json",
    "dino_dtr":             OFFLINE_DATA_DIR / "DINO_DTR.json",
    "changeos_4level":      OFFLINE_DATA_DIR / "Changeos_Building_4level.json",
    "changemamba_3level":   OFFLINE_DATA_DIR / "ChangeMamba_Building_3level.json",
    "changemamba_road":     OFFLINE_DATA_DIR / "ChangeMamba_Road.json",
}


# ==================== Online services ====================
# Set tool_mode in disasteragent/config/settings.py to "offline" or "online".
# Start the services separately. They read images from shared paths, so no files are uploaded.
# Individual services can override these HTTP defaults by setting the same keys.
ONLINE_REQUEST_CONFIG = {
    "timeout": 300.0,        # Timeout per HTTP request in seconds
    "check_health": True,   # Require status="ready" from /health before inference.
}
ONLINE_SERVICE_CONFIGS = {
    "sam3_segment": {
        "base_url": "http://127.0.0.1:8769",
        # With concepts=None, SAM3 uses all configured concepts. An empty list skips the request.
        # Set confidence_threshold or min_mask_area in request_options to override service defaults.
        "request_options": {"save_visualization": True},
    },
    "dino_dtr": {"base_url": "http://127.0.0.1:8765"},
    "changeos_4level": {"base_url": "http://127.0.0.1:8766"},
    "changemamba_3level": {"base_url": "http://127.0.0.1:8767"},
    "changemamba_road": {"base_url": "http://127.0.0.1:8768"},
}





# Both modes share the label mappings and STPG settings below.
# ==================== CreateSTPGTool ====================
# Pass the image paths to run(). The constructor takes no arguments.
CREATE_STPG_CONFIG = {}


# ==================== SpatialPerceptionTool ====================
SPATIAL_PERCEPTION_CONFIG = {
    "offline_json_path":    OFFLINE_DATA_PATHS["sam3_segment"],
    "online_service":       ONLINE_SERVICE_CONFIGS["sam3_segment"],
}


# ==================== TemporalChangePerceptionTool ====================
TEMPORAL_CHANGE_CONFIG = {
    "min_iou":  0.3,                    # Minimum IoU for matching regions across time
    "top_k":    1,                      # Maximum number of matches per region
}

# ==================== BuildingAssessTool ====================
BUILDING_ASSESS_CONFIG = {
    "offline_json_4level":  OFFLINE_DATA_PATHS["changeos_4level"],
    "offline_json_3level":  OFFLINE_DATA_PATHS["changemamba_3level"],
    "online_services": {
        "sam3": ONLINE_SERVICE_CONFIGS["sam3_segment"],
        "4-level": ONLINE_SERVICE_CONFIGS["changeos_4level"],
        "3-level": ONLINE_SERVICE_CONFIGS["changemamba_3level"],
    },

    # Building damage labels (0 denotes an unknown classification).
    "dam4_labels": {1: "No-damage", 2: "Minor-damage", 3: "Major-damage", 4: "Destroyed"},
    "dam3_labels": {1: "Intact", 2: "Damaged", 3: "Destroyed"},
}


# ==================== RoadDamageAnalysisTool ====================
ROAD_DAMAGE_CONFIG = {
    "offline_json_path":    OFFLINE_DATA_PATHS["changemamba_road"],
    "online_service":       ONLINE_SERVICE_CONFIGS["changemamba_road"],

    # Road labels (0 is unused, 1 is intact, 2 is flood-submerged, 3 is debris-covered).
    "damage_labels": {1: "Intact", 2: "Flood-submerged", 3: "Debris-covered"},
}


# ==================== DisasterTypeRecognitionTool ====================
DISASTER_TYPE_CONFIG = {
    "offline_json_path":    OFFLINE_DATA_PATHS["dino_dtr"],
    "online_service":       ONLINE_SERVICE_CONFIGS["dino_dtr"],
}



# ==================== Constructor arguments by tool name ====================
TOOL_CONFIGS = {
    "create_stpg":                  CREATE_STPG_CONFIG,
    "spatial_perception":           SPATIAL_PERCEPTION_CONFIG,
    "temporal_change_perception":   TEMPORAL_CHANGE_CONFIG,
    "building_assess":              BUILDING_ASSESS_CONFIG,
    "road_damage_analysis":         ROAD_DAMAGE_CONFIG,
    "disaster_type_recognition":    DISASTER_TYPE_CONFIG,
}
