import os
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))

    import disasteragent
    from disasteragent.config.settings import get_settings

    required = ("VLM_BASE_URL", "VLM_MODEL", "DASHSCOPE_API_KEY")
    missing = [name for name in required if not os.environ.get(name, "").strip()]
    if missing:
        raise SystemExit("Set these environment variables first: " + ", ".join(missing))

    settings = get_settings()
    settings.api_base = os.environ["VLM_BASE_URL"].strip()
    settings.model = os.environ["VLM_MODEL"].strip()
    settings.api_key = os.environ["DASHSCOPE_API_KEY"].strip()

    settings.tool_mode = "offline"

    result = disasteragent.run(
        pre_image_path=str(root / "data/beriut_explosion_pre_7.png"),
        post_image_path=str(root / "data/beriut_explosion_post_7.png"),
        task_description="Generate a comprehensive disaster report, including disaster description and recovery advice.",
    )
    
    # result = disasteragent.run(
    #     pre_image_path=str(root / "data/nepal-flooding_00000002_pre_disaster_part2.png"),
    #     post_image_path=str(root / "data/nepal-flooding_00000002_post_disaster_part2.png"),
    #     task_description="Describe the disaster change on this area.",
    # )


if __name__ == "__main__":
    main()
