"""Provide a shared VLM or LLM client for the DisasterAgent workflow.

Brain handles text and multimodal requests, tool planning, and JSON parsing
across skill routing, perception, reasoning, verification, and generation.
It accepts an API key from the caller or the environment. The model produces
a JSON tool plan that Brain executes locally.
"""

from __future__ import annotations

import base64
import inspect
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional, Union

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

_logger = logging.getLogger(__name__)
PlanProgress = Callable[[list[dict], list[dict]], None]


class Brain:
    """Use a single model configuration throughout the workflow."""

    def __init__(
        self,
        model: str = "qwen-vl-max",
        api_key: Optional[str] = None,
        api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature: float = 0.0,
        top_p: float = 0.1,
        enable_thinking: bool = False,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY", "")
        self.api_base = api_base
        self.temperature = temperature
        self.top_p = top_p
        self.enable_thinking = enable_thinking

        if not self.api_key:
            raise ValueError(
                "No API key provided. Set DASHSCOPE_API_KEY or pass the api_key argument."
            )

        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            top_p=top_p,
            api_key=self.api_key,
            base_url=api_base,
            #extra_body={"enable_thinking": enable_thinking},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

    # ==================== Image encoding ====================

    @staticmethod
    def encode_image(image_path: str) -> dict:
        """Encode an image file as a LangChain multimodal content block."""
        img_data = Path(image_path).read_bytes()
        b64 = base64.b64encode(img_data).decode("utf-8")
        suffix = Path(image_path).suffix.lstrip(".").lower()
        mime = {
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "tif": "image/tiff",
            "tiff": "image/tiff",
        }.get(suffix, "image/png")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        }

    @staticmethod
    def text(content: str) -> dict:
        """Build a text content block."""
        return {"type": "text", "text": content}

    # ==================== Text chat ====================

    def chat(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Send a text prompt and return the model's response as text."""
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=user_prompt))
        response = self.llm.invoke(messages)
        return response.content

    # ==================== Multimodal chat ====================

    def chat_with_content(
        self,
        content_parts: list[dict],
        system_prompt: Optional[str] = None,
    ) -> str:
        """Send a sequence of text and image blocks in any order."""
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=content_parts))
        response = self.llm.invoke(messages)
        return response.content

    # ==================== JSON parsing ====================

    @staticmethod
    def parse_json(text: str) -> dict | list:
        """Extract and parse JSON from a model response, including fenced Markdown blocks."""
        text = text.strip()

        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:])
            if text.rstrip().endswith("```"):
                text = text.rstrip()[:-3].strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        match = re.search(r"\[[\s\S]*\]", text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        raise ValueError(f"Could not parse JSON from the model response:\n{text[:500]}")

    # ==================== JSON chat helpers ====================

    def chat_json(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
    ) -> dict | list:
        """Send a text prompt and parse the response as JSON."""
        raw = self.chat(user_prompt=user_prompt, system_prompt=system_prompt)
        return self.parse_json(raw)

    def chat_with_content_json(
        self,
        content_parts: list[dict],
        system_prompt: Optional[str] = None,
    ) -> dict | list:
        """Send a multimodal prompt and parse the response as JSON."""
        raw = self.chat_with_content(
            content_parts=content_parts, system_prompt=system_prompt
        )
        return self.parse_json(raw)

    # ==================== Tool planning and execution ====================

    @staticmethod
    def _build_tool_descriptions(tools: list) -> str:
        """Describe the available tool instances for the model."""
        lines = []
        for t in tools:
            sig = inspect.signature(t.run)
            params = []
            for name, param in sig.parameters.items():
                if name == "self":
                    continue
                ann = param.annotation
                type_str = (
                    ann.__name__
                    if hasattr(ann, "__name__")
                    else str(ann)
                    if ann != inspect.Parameter.empty
                    else "Any"
                )
                params.append(f"{name}: {type_str}")
            params_str = ", ".join(params)
            lines.append(f"  - {t.name}({params_str}): {t.description}")
        return "\n".join(lines)

    def plan_tool_calls(
        self,
        tools: list,
        user_prompt: Optional[str] = None,
        content_parts: Optional[list[dict]] = None,
        system_prompt: Optional[str] = None,
    ) -> list[dict]:
        """Ask the model to plan an ordered sequence of tool calls in JSON.

        The model receives the prompt and tool descriptions. Execution occurs locally.
        """
        tools_text = self._build_tool_descriptions(tools)

        plan_instruction = (
            "\n\n## Available Tools\n"
            f"{tools_text}\n\n"
            "## Output Requirements\n"
            "Based on the task, plan the tool call order and parameters.\n"
            "Output ONLY the following JSON format:\n"
            "```json\n"
            '{"steps": [\n'
            '  {"step": 1, "tool": "tool_name", "args": {"param1": "value1"}},\n'
            '  {"step": 2, "tool": "tool_name", "args": {"param1": "$step_1", "param2": "value2"}}\n'
            "]}\n"
            "```\n"
            "Rules:\n"
            '- Use "$step_N" to reference the return value of step N\n'
            "- Output ONLY JSON, no explanation\n"
        )

        if content_parts:
            full_parts = list(content_parts) + [Brain.text(plan_instruction)]
            raw = self.chat_with_content(full_parts, system_prompt=system_prompt)
        elif user_prompt:
            raw = self.chat(
                user_prompt=user_prompt + plan_instruction,
                system_prompt=system_prompt,
            )
        else:
            raise ValueError("Provide either user_prompt or content_parts.")

        plan_data = self.parse_json(raw)
        steps = (
            plan_data.get("steps", [])
            if isinstance(plan_data, dict)
            else plan_data
        )
        _logger.debug(f"  [Brain] The model generated a tool plan with {len(steps)} steps.")
        return steps

    @staticmethod
    def execute_plan(
        plan: list[dict],
        tools: list,
        *,
        on_progress: Optional[PlanProgress] = None,
    ) -> tuple[dict[int, Any], list[dict]]:
        """Execute the plan in order, resolving "$step_N" references to earlier results."""
        tool_map = {t.name: t for t in tools}
        step_results: dict[int, Any] = {}
        execution_log: list[dict] = []

        if on_progress is not None:
            on_progress(plan, execution_log)

        for step_info in plan:
            step_num = step_info["step"]
            tool_name = step_info["tool"]
            raw_args = step_info.get("args", {})

            resolved_args: dict[str, Any] = {}
            for k, v in raw_args.items():
                if isinstance(v, str) and v.startswith("$step_"):
                    ref_num = int(v.split("_", 1)[1])
                    if ref_num not in step_results:
                        raise ValueError(
                            f"Step {step_num} refers to $step_{ref_num} before it has run."
                        )
                    resolved_args[k] = step_results[ref_num]
                else:
                    resolved_args[k] = v

            _logger.debug(f"  [Brain] Step {step_num}: {tool_name}(...)")

            try:
                tool = tool_map[tool_name]
                result = tool.run(**resolved_args)
                step_results[step_num] = result
                entry = {
                    "step": step_num,
                    "tool": tool_name,
                    "status": "success",
                    "result_type": type(result).__name__,
                }
                if getattr(tool, "last_notice", None):
                    entry["status"], entry["message"] = tool.last_notice
                execution_log.append(entry)
                _logger.debug(f"           -> {type(result).__name__}")
            except Exception as e:
                execution_log.append({
                    "step": step_num,
                    "tool": tool_name,
                    "status": "error",
                    "error": str(e),
                })
                _logger.debug(f"           -> FAILED: {e}")

            if on_progress is not None:
                on_progress(plan, execution_log)

        return step_results, execution_log

    def plan_and_execute(
        self,
        tools: list,
        user_prompt: Optional[str] = None,
        content_parts: Optional[list[dict]] = None,
        system_prompt: Optional[str] = None,
        *,
        on_progress: Optional[PlanProgress] = None,
    ) -> tuple[list[dict], dict[int, Any], list[dict]]:
        """Generate a JSON tool plan and execute its steps in order.

        Returns:
            A tuple of (plan, step_results, execution_log).
        """
        plan = self.plan_tool_calls(
            tools=tools,
            user_prompt=user_prompt,
            content_parts=content_parts,
            system_prompt=system_prompt,
        )
        step_results, execution_log = self.execute_plan(plan, tools, on_progress=on_progress)
        return plan, step_results, execution_log

    def __repr__(self) -> str:
        return (
            f"<Brain model={self.model!r} "
            f"temperature={self.temperature} "
            f"top_p={self.top_p}>"
        )
