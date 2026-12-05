from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ai_engineer_project.agent.tools.base import BaseTool

DOCUMENTS: Mapping[str, str] = MappingProxyType(
    {
        "python": "Python is a programming language.",
        "fastapi": "FastAPI is a Python web framework.",
        "postgresql": "PostgreSQL is a relational database.",
    }
)


def search(query: str) -> dict[str, Any]:
    """Search the read-only DOCUMENTS dataset for entries matching query."""
    normalized = query.strip().lower()
    if not normalized:
        return {
            "matches": {},
            "message": "Please provide a non-empty search query.",
        }

    matches = {
        key: value
        for key, value in DOCUMENTS.items()
        if normalized in key.lower() or normalized in value.lower()
    }
    if not matches:
        return {
            "matches": {},
            "message": f"No matching documents found for '{query.strip()}'.",
        }
    return {"matches": matches}


class LookupArgs(BaseModel):
    """Validated input schema for read-only document lookup."""

    query: str = Field(
        min_length=1,
        description="Keyword or topic to search in the local document dataset.",
    )

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Search query must not be blank.")
        return stripped


class LookupTool(BaseTool[LookupArgs]):
    """Read-only tool that searches the local DOCUMENTS dataset."""

    name = "lookup"
    description = "Search the local read-only document dataset for matching information."
    args_schema = LookupArgs

    def run(self, args: LookupArgs) -> dict[str, Any]:
        return search(args.query)
