import os
import shutil
import sys
import unicodedata
from pathlib import Path, PureWindowsPath


_LOGO = (
    "",
    "  ██████╗  ██╗ ███████╗  █████╗  ███████╗ ████████╗ ███████╗ ██████╗",
    "  ██╔══██╗ ██║ ██╔════╝ ██╔══██╗ ██╔════╝ ╚══██╔══╝ ██╔════╝ ██╔══██╗",
    "  ██║  ██║ ██║ ███████╗ ███████║ ███████╗    ██║    █████╗   ██████╔╝",
    "  ██║  ██║ ██║ ╚════██║ ██╔══██║ ╚════██║    ██║    ██╔══╝   ██╔══██╗",
    "  ██████╔╝ ██║ ███████║ ██║  ██║ ███████║    ██║    ███████╗ ██║  ██║",
    "  ╚═════╝  ╚═╝ ╚══════╝ ╚═╝  ╚═╝ ╚══════╝    ╚═╝    ╚══════╝ ╚═╝  ╚═╝",
    "",
    "             █████╗   ██████╗  ███████╗ ███╗   ██╗ ████████╗",
    "            ██╔══██╗ ██╔════╝  ██╔════╝ ████╗  ██║ ╚══██╔══╝",
    "            ███████║ ██║  ███╗ █████╗   ██╔██╗ ██║    ██║",
    "            ██╔══██║ ██║   ██║ ██╔══╝   ██║╚██╗██║    ██║",
    "            ██║  ██║ ╚██████╔╝ ███████╗ ██║ ╚████║    ██║",
    "            ╚═╝  ╚═╝  ╚═════╝  ╚══════╝ ╚═╝  ╚═══╝    ╚═╝",
    "",
)


def _width(text: str) -> int:
    return sum(
        2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        for char in text if not unicodedata.combining(char)
    )


def _fit(value: str, width: int) -> str:
    text = "".join(char if char.isprintable() else " " for char in str(value))
    if _width(text) > width:
        half = (width - 3) // 2
        start, end = text[:half], text[-half:]
        while _width(start + end) > width - 3:
            start, end = start[:-1], end[1:]
        text = start + "..." + end
    return text + " " * (width - _width(text))


def _field(label: str, value: str) -> str:
    return f"|  {label:<23}{_fit(value, 49)}  |"


def print_run_header(
    *, task_id: str, model: str, tool_mode: str, pre_image_path: str, post_image_path: str
) -> None:
    border = "+" + "=" * 76 + "+"
    rows = [
        border,
        *(f"|  {line:<72}  |" for line in _LOGO),
        "+" + "-" * 76 + "+",
        _field("Task ID", task_id),
        _field("Model", model),
        _field("Perception Tool Mode", tool_mode.capitalize()),
        _field("Pre-image", PureWindowsPath(pre_image_path).name if pre_image_path else "-"),
        _field("Post-image", PureWindowsPath(post_image_path).name if post_image_path else "-"),
        border,
    ]
    print("\n".join(rows), flush=True)


_DIVIDER = "+" + "-" * 76 + "+"
_TOOL_LABELS = {
    "create_stpg": "STPG Initialization",
    "building_assess": "Building Damage Assessment",
    "road_damage_analysis": "Road Damage Assessment",
    "building_disaster_count": "Building Damage Statistics",
}
_STEP_STATUS = {"success": "DONE", "error": "FAILED", "skipped": "SKIPPED", "warning": "WARNING"}


def _status_row(title: str, status: str) -> str:
    badge = f"[ {status} ]"
    return f"|  {_fit(title, 72 - len(badge))}{badge}  |"


def _stage(number: int, title: str, config: dict, status: str) -> list[str]:
    total = 3 if config.get("pipeline") == "vqa_short" else 4
    heading = _status_row(f"[{number}/{total}]  {title}", status)
    return ["", _DIVIDER, heading, _DIVIDER]


def print_skill_routing(name: str, config: dict, fallback: bool) -> None:
    status = "WARNING" if fallback else "SUCCESS"
    rows = _stage(1, "SKILL ROUTING", config, status if name else "FAILED")
    display_name = name.replace("_", " ").title().replace("Vqa ", "VQA ")
    rows.append(_field("Selected Skill", display_name or "None"))
    if fallback:
        reason = "Invalid selection; using fallback skill." if name else "No skills available."
        rows.append(_field("Routing Warning", reason))
    rows.append(_DIVIDER)
    print("\n".join(rows), flush=True)


def _claim_lines(text: str, width: int = 57) -> list[str]:
    lines = []
    current = ""
    used = 0
    for word in text.split():
        if current and used + 1 + _width(word) > width:
            lines.append(current)
            current = ""
            used = 0
        if current:
            current += " "
            used += 1
        for char in word:
            cells = _width(char)
            if used + cells > width:
                lines.append(current)
                current = ""
                used = 0
            current += char
            used += cells
    return lines + [current]


def _progress_row(label: str, done: int, total: int) -> str:
    filled = round(32 * done / total)
    bar = "█" * filled + "-" * (32 - filled)
    value = f"{done}/{total}   {done / total:.1%}"
    return f"|  {label:<14}[{bar}]{value:>24}  |"


class _LivePanel:
    def __init__(self):
        self.height = 0
        self.live = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"

    def _draw(self, status: str = "RUNNING"):
        final = status != "RUNNING"
        if not final and not self.live:
            return
        columns, height = shutil.get_terminal_size()
        if not final and (columns < 78 or height < 13):
            return
        rows = self._rows(status, None if final else height - 1)
        rewind = f"\033[{self.height}F\033[J" if self.height else ""
        print(rewind + "\n".join(rows), flush=True)
        self.height = 0 if final else len(rows)


class EvidenceProgress(_LivePanel):
    _names = {
        "experience": "Experience Evidence",
        "changing": "Semantic Change",
        "grounding": "Visual Grounding",
    }

    def __init__(self, config: dict, threshold: float):
        super().__init__()
        self.threshold = threshold
        self.tasks = {
            key: ("Waiting", "PENDING") if config.get("enable_" + key, True)
            else ("Disabled", "SKIPPED")
            for key in self._names
        }
        self.claims = []
        self.notices = {}
        self.active = None

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        if error_type and self.active:
            self.tasks[self.active] = ("Interrupted", "FAILED")
            for key, (_, status) in self.tasks.items():
                if status == "PENDING":
                    self.tasks[key] = ("Not run", "SKIPPED")
        status = "FAILED" if error_type else "PARTIAL" if self.notices else "SUCCESS"
        self._draw(status)

    def start(self, key: str, detail: str):
        self.active = key
        self.tasks[key] = (detail, "RUNNING")
        if key == "changing" and self.tasks["grounding"][1] == "PENDING":
            self.tasks["grounding"] = ("Waiting for verification", "PENDING")
        self._draw()

    def warn(self, message: str):
        self.notices.setdefault(self.active, []).append(message)

    def finish(self, detail: str, *, skipped: bool = False):
        status = "WARNING" if self.active in self.notices else "SKIPPED" if skipped else "DONE"
        self.tasks[self.active] = (detail, status)
        self.active = None

    def verification(self, claims):
        self.claims = [claim for claim in claims if claim.id != "claim_disaster_type"]
        total = len(self.claims)
        if not total:
            return
        done = sum(claim.confidence is not None for claim in self.claims)
        detail = f"Verifying claim {done+1:02d}/{total:02d}" if done < total else "Verification complete"
        self.tasks["changing"] = (detail, "RUNNING")
        self._draw()

    def _chain_rows(self, max_rows: int | None) -> list[str]:
        total = len(self.claims)
        done = sum(claim.confidence is not None for claim in self.claims)
        footer = [_DIVIDER, _progress_row("Verification", done, total), _DIVIDER]
        threshold = f"Threshold = {self.threshold * 100:g}%"
        header = [
            f"|  {'Evidence Chain':<40}{threshold:>32}  |",
            _DIVIDER,
            f"|    ID  {'Claim':<57}{'Score':>9}  |",
        ]
        rows = []
        focus = 0
        for index, claim in enumerate(self.claims):
            current = index == done and self.tasks["changing"][1] == "RUNNING"
            if current or done == total and index == total - 1:
                focus = len(rows)
            marker = ">" if current else " "
            score = "--" if claim.confidence is None else f"{claim.confidence:.1%}"
            for line_num, line in enumerate(_claim_lines(claim.text)):
                prefix = f"{marker} {index + 1:02d}  " if not line_num else " " * 6
                rows.append(f"|  {prefix}{_fit(line, 57)}{score if not line_num else '':>9}  |")
        if max_rows is not None:
            capacity = max_rows - len(header) - len(footer)
            if capacity <= 0:
                return footer
            if len(rows) > capacity:
                start = min(max(0, focus - capacity // 2), len(rows) - capacity)
                rows = rows[start:start + capacity]
        return header + rows + footer

    def _rows(self, status: str, limit: int | None) -> list[str]:
        rows = _stage(3, "EVIDENCE AUGMENTATION", {}, status)
        for key, name in self._names.items():
            detail, task_status = self.tasks[key]
            rows.append(_status_row(f"{name:<25}{detail}", task_status))
            if limit is None:
                for notice in self.notices.get(key, []):
                    rows.append(f"|    {_fit(notice, 70)}  |")
        rows.append(_DIVIDER)
        if self.claims:
            rows.extend(self._chain_rows(None if limit is None else limit - len(rows)))
        return rows


def _tool_label(step: dict) -> str:
    name = step.get("tool", "unknown")
    if name == "spatial_perception":
        phase = step.get("args", {}).get("phase")
        if phase in ("pre", "post"):
            return f"Spatial Perception ({phase.title()}-event)"
    return _TOOL_LABELS.get(name, name.replace("_", " ").title())


class PerceptionProgress(_LivePanel):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.plan = []
        self.entries = []
        self.stpg = None

    def __enter__(self):
        self._draw()
        return self

    def __exit__(self, error_type, error, traceback):
        if error_type:
            self._draw("FAILED")

    def update(self, plan: list, execution_log: list):
        self.plan = plan
        self.entries = execution_log
        self._draw()

    def finish(self, stpg):
        self.stpg = stpg
        status = "SUCCESS"
        if stpg is None or not self.entries:
            status = "FAILED"
        elif any(entry["status"] != "success" for entry in self.entries):
            status = "PARTIAL"
        self._draw(status)

    def _rows(self, status: str, limit: int | None) -> list[str]:
        rows = _stage(2, "PERCEPTION", self.config, status)
        done, total = len(self.entries), len(self.plan)
        if not total:
            message = "Planning tool calls..." if limit is not None else "No tool plan available."
            return rows + [f"|  {message:<72}  |", _DIVIDER]

        start, stop = 0, total
        if limit is not None:
            capacity = limit - len(rows) - 3
            start = max(0, min(done - capacity // 2, total - capacity))
            stop = min(total, start + capacity)
        for index in range(start, stop):
            step = self.plan[index]
            number = str(step.get("step", index + 1)).zfill(2)
            label = f"{number}   {_tool_label(step)}"
            detail = None
            if index < done:
                entry = self.entries[index]
                badge = _STEP_STATUS.get(entry["status"], "UNKNOWN")
                detail = entry.get("error") or entry.get("message")
            elif status == "FAILED":
                badge = "FAILED" if index == done else "SKIPPED"
            else:
                badge = "RUNNING" if index == done else "PENDING"
            rows.append(_status_row(label, badge))
            if detail and limit is None:
                rows.append(f"|       {_fit(detail, 67)}  |")
        rows.extend([_DIVIDER, _progress_row("Progress", done, total), _DIVIDER])
        if limit is None:
            rows.extend(_perception_summary(self.stpg))
        return rows


def _perception_summary(stpg) -> list[str]:
    if stpg is None:
        return [_field("STPG Memory", "Unavailable"), _DIVIDER]
    rows = []
    if stpg.disaster_type:
        score = stpg.disaster_confidence
        rows.extend([
            _field("Disaster Type", stpg.disaster_type.replace("_", " ").title()),
            _field("Confidence", f"{score:.2%}" if score is not None else "N/A"),
            _DIVIDER,
        ])
    pre_count = len(stpg.pre_graph.regions)
    post_count = len(stpg.post_graph.regions)
    edge_count = len(stpg.evolution_edges.edges)
    rows.extend([
        f"|  {'STPG Memory':<21}{'Pre-event':^18}{'Post-event':^18}{'':15}  |",
        f"|  {'Nodes':<21}{pre_count:^18}{post_count:^18}{'':15}  |",
        f"|  {'Evolution Edges':<21}{edge_count:^36}{'':15}  |",
        _DIVIDER,
    ])
    return rows


class ReportProgress(_LivePanel):
    def __init__(self, stages: list[dict]):
        super().__init__()
        self.names = [
            "Report" if stage.get("name") == "default"
            else stage.get("name", f"stage_{index}").replace("_", " ").title()
            for index, stage in enumerate(stages, 1)
        ]
        self.results = []
        self.notices = []

    def __enter__(self):
        self._draw()
        return self

    def __exit__(self, error_type, error, traceback):
        if error_type or "DONE" not in self.results:
            self._draw("FAILED")
        elif "FAILED" in self.results or self.notices:
            self._draw("PARTIAL")
        else:
            self._draw("SUCCESS")

    def advance(self, error: str | None = None):
        self.results.append("FAILED" if error else "DONE")
        if error:
            self.notices.append(error)
        if len(self.results) < len(self.names):
            self._draw()

    def abort(self, reason: str):
        self.notices.append(reason)
        self.results = ["SKIPPED"] * len(self.names)
        self._draw("FAILED")

    def _rows(self, status: str, limit: int | None) -> list[str]:
        rows = _stage(4, "REPORT GENERATION", {}, status)
        current = len(self.results)
        start, stop = 0, len(self.names)
        if limit is not None:
            capacity = limit - len(rows) - 1
            start = max(0, min(current - capacity // 2, stop - capacity))
            stop = min(stop, start + capacity)
        for index in range(start, stop):
            if index < current:
                badge = self.results[index]
            elif status == "FAILED":
                badge = "FAILED" if index == current else "SKIPPED"
            else:
                badge = "RUNNING" if index == current else "PENDING"
            rows.append(_status_row(f"{index + 1:02d}   {self.names[index]}", badge))
        if limit is None:
            rows.extend(f"|    {_fit(message, 70)}  |" for message in self.notices)
        rows.append(_DIVIDER)
        return rows


class VQAProgress(_LivePanel):
    """Display the three steps of a short VQA task in one live panel."""

    steps = ("Statistics Summary", "Answer Generation", "Save Results")

    def __init__(self):
        super().__init__()
        self.done = 0
        self.answer = ""
        self.error = ""

    def __enter__(self):
        self._draw()
        return self

    def __exit__(self, error_type, error, traceback):
        if error_type or self.error:
            self._draw("FAILED")
        else:
            self.done = len(self.steps)
            self._draw("SUCCESS")

    def advance(self):
        self.done += 1
        self._draw()

    def _rows(self, status: str, limit: int | None) -> list[str]:
        rows = _stage(3, "VQA ANSWER", {"pipeline": "vqa_short"}, status)
        for index, label in enumerate(self.steps):
            if index < self.done:
                badge = "DONE"
            elif status == "FAILED":
                badge = "FAILED" if index == self.done else "SKIPPED"
            else:
                badge = "RUNNING" if index == self.done else "PENDING"
            rows.append(_status_row(f"{index + 1:02d}   {label}", badge))
        rows.extend([_DIVIDER, _progress_row("Progress", self.done, len(self.steps)), _DIVIDER])
        if limit is None and (self.answer or self.error):
            label = "Error" if self.error else "Answer"
            for index, line in enumerate(_claim_lines(self.error or self.answer, 49)):
                rows.append(_field(label if index == 0 else "", line))
            rows.append(_DIVIDER)
        return rows


def _report_files(folder: Path, state: dict) -> list[str]:
    outputs = state.get("generation_outputs") or {}
    if state.get("current_stage") == "vqa_answer":
        files = ["perception_plan.json"]
        if outputs:
            files.extend(["statistics_summary.txt", "final_report.txt"])
        entries = ["STPG/"] if state.get("stpg") is not None and (folder / "STPG").is_dir() else []
        return entries + [name for name in files if (folder / name).is_file()]

    directories = {
        "STPG": state.get("stpg") is not None,
        "experience_evidence": bool(state.get("experience_evidence")),
        "changing_evidence": state.get("evidence_chain") is not None or bool(outputs),
        "grounding_evidence": bool(state.get("grounding_evidence")),
        "visual_reference": bool(state.get("visual_reference")),
    }
    entries = [name + "/" for name, used in directories.items() if used and (folder / name).is_dir()]
    files = ["perception_plan.json"]
    files.extend(f"{key}.txt" for key in outputs if key not in ("description", "advice"))
    if outputs:
        files.append("final_report.txt")
    entries.extend(name for name in dict.fromkeys(files) if (folder / name).is_file())
    return entries


def print_workflow_summary(state: dict, project_root: Path) -> None:
    folder = Path(state["output_dir"])
    path = folder.resolve()
    root = project_root.resolve()
    if path.is_relative_to(root):
        path = path.relative_to(root)
    files = _report_files(folder, state)
    outputs = state.get("generation_outputs") or {}
    successful = sum(bool(value.strip()) and not value.startswith("[ERROR]") for value in outputs.values())
    if not successful:
        title = "WORKFLOW FAILED"
    elif state.get("errors") or successful < len(outputs):
        title = "WORKFLOW COMPLETED WITH ERRORS"
    else:
        title = "WORKFLOW COMPLETED"
    border = "+" + "=" * 76 + "+"
    rows = ["", border, f"|{title:^76}|", _DIVIDER]
    directory = path.as_posix().rstrip("/") + "/"
    for index, line in enumerate(_claim_lines(directory, 49)):
        rows.append(_field("Output Directory" if not index else "", line))
    rows.extend([_DIVIDER, _field("Output Files", ""), "|" + " " * 76 + "|"])
    for index, name in enumerate(files, 1):
        branch = "└── " if index == len(files) else "├── "
        rows.append(f"|  {branch}{_fit(name, 68)}  |")
    if not files:
        rows.append(_field("No files generated.", ""))
    rows.append(border)
    print("\n".join(rows), flush=True)
