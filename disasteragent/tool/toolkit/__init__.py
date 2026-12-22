"""Register the perception and statistics tools in the shared tool registry."""
from disasteragent.tool.toolkit.tool_register import BaseTool, ToolRegistry, register_tool  # noqa: F401
from disasteragent.tool.toolkit.perception_tool import (  # noqa: F401
    CreateSTPGTool,
    SpatialPerceptionTool,
    TemporalChangePerceptionTool,
    BuildingAssessTool,
    RoadDamageAnalysisTool,
    DisasterTypeRecognitionTool,
)
from disasteragent.tool.toolkit.clac_tool import (  # noqa: F401
    BuildingDisasterCountTool,
    RoadDamagePixelRatioTool,
    DisasterTypeSummaryTool,
)