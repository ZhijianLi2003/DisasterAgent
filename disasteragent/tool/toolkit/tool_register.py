"""Register, look up, and instantiate tools by name.

The @register_tool decorator adds each tool class to the global ToolRegistry.

Example:
    from disasteragent.tool.toolkit.tool_register import (
        BaseTool, ToolRegistry, register_tool,
    )

    @register_tool
    class MyTool(BaseTool):
        name = "my_tool"
        description = "Return the supplied value."

        def run(self, value):
            return value

    names = ToolRegistry.list_names()
    tool = ToolRegistry.create("my_tool")
"""
from typing import Any, Dict, List, Type


class BaseTool:
    """Define the interface shared by all tools.

    Subclasses provide a unique name, a short description, and a run()
    method that implements the tool's behavior.
    """

    name: str = ""
    description: str = ""
    last_notice: tuple[str, str] | None = None

    def run(self, **kwargs) -> Any:
        raise NotImplementedError("Subclasses must implement run().")

    def __call__(self, **kwargs) -> Any:
        return self.run(**kwargs)

    def __repr__(self) -> str:
        return f"<Tool: {self.name}>"


class ToolRegistry:
    """Manage the registered tool classes."""

    _registry: Dict[str, Type[BaseTool]] = {}

    @classmethod
    def register(cls, tool_cls: Type[BaseTool]) -> Type[BaseTool]:
        """Register a tool class under its name."""
        if not tool_cls.name:
            raise ValueError(f"{tool_cls.__name__} must define a nonempty name.")
        cls._registry[tool_cls.name] = tool_cls
        return tool_cls

    @classmethod
    def get(cls, name: str) -> Type[BaseTool]:
        """Look up a tool class by name without creating an instance."""
        if name not in cls._registry:
            raise KeyError(f"Tool '{name}' is not registered. Registered tools: {list(cls._registry.keys())}")
        return cls._registry[name]

    @classmethod
    def create(cls, name: str, **kwargs) -> BaseTool:
        """Create a tool instance by name and pass through the constructor arguments."""
        tool_cls = cls.get(name)
        return tool_cls(**kwargs)

    @classmethod
    def list_tools(cls) -> List[Dict[str, str]]:
        """List the name and description of each registered tool."""
        return [
            {"name": t.name, "description": t.description}
            for t in cls._registry.values()
        ]

    @classmethod
    def list_names(cls) -> List[str]:
        """List the names of all registered tools."""
        return list(cls._registry.keys())

    @classmethod
    def has(cls, name: str) -> bool:
        """Check whether a tool name is registered."""
        return name in cls._registry


def register_tool(cls: Type[BaseTool]) -> Type[BaseTool]:
    """Register the decorated tool class with ToolRegistry."""
    ToolRegistry.register(cls)
    return cls
