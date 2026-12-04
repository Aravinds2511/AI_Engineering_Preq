import json
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ValidationError


class ToolValidationError(Exception):
    """Raised when tool arguments fail JSON parsing or Pydantic validation."""


class ToolExecutionError(Exception):
    """Raised when a tool cannot be found or fails during execution."""


class BaseTool[ArgsT: BaseModel](ABC):
    """Abstract base class for typed, schema-validated agent tools."""

    name: str
    description: str
    args_schema: type[ArgsT]

    @property
    def parameters(self) -> dict[str, Any]:
        """Return the JSON Schema for this tool's arguments."""
        return self.args_schema.model_json_schema()

    def to_tool_definition(self) -> dict[str, Any]:
        """Serialize this tool into the standard OpenAI/Ollama tool definition format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def validate_args(self, raw_args: dict[str, Any] | str | ArgsT) -> ArgsT:
        """Parse (if JSON string) and validate raw arguments against args_schema."""
        if isinstance(raw_args, self.args_schema):
            return raw_args

        parsed: Any = raw_args
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                raise ToolValidationError(
                    f"Invalid JSON arguments for tool '{self.name}': {exc}"
                ) from exc

        try:
            return self.args_schema.model_validate(parsed)
        except ValidationError as exc:
            raise ToolValidationError(
                f"Invalid arguments for tool '{self.name}': {exc}"
            ) from exc

    @abstractmethod
    def run(self, args: ArgsT) -> Any:
        """Execute the tool with validated, typed arguments."""

    def execute(self, raw_args: dict[str, Any] | str | ArgsT) -> Any:
        """Validate raw arguments and execute the tool."""
        return self.run(self.validate_args(raw_args))
