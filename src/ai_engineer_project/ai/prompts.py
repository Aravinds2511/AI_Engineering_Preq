from pydantic import BaseModel, Field


class RenderedPrompt(BaseModel):
    """Rendered prompt text together with its template provenance."""

    prompt: str
    system_prompt: str | None = None
    prompt_name: str
    prompt_version: str


class PromptTemplate(BaseModel):
    """Versioned prompt template with optional system prompt and variable substitution."""

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    user_template: str = Field(min_length=1)
    system_template: str | None = None
    description: str = ""

    def render(self, **variables: object) -> RenderedPrompt:
        """Render system and user templates using Python str.format substitution."""
        try:
            rendered_user = self.user_template.format(**variables)
            rendered_system = (
                self.system_template.format(**variables)
                if self.system_template is not None
                else None
            )
        except KeyError as exc:
            raise ValueError(
                f"Missing variable {exc} for prompt template '{self.name}' v{self.version}"
            ) from exc

        return RenderedPrompt(
            prompt=rendered_user,
            system_prompt=rendered_system,
            prompt_name=self.name,
            prompt_version=self.version,
        )


class PromptRegistry:
    """In-memory registry for versioned prompt templates."""

    def __init__(self, *, load_defaults: bool = True) -> None:
        self._templates: dict[str, dict[str, PromptTemplate]] = {}
        self._latest_version: dict[str, str] = {}
        if load_defaults:
            self._register_defaults()

    def register(self, template: PromptTemplate, *, set_latest: bool = True) -> None:
        """Register a versioned prompt template."""
        versions = self._templates.setdefault(template.name, {})
        versions[template.version] = template
        if set_latest or template.name not in self._latest_version:
            self._latest_version[template.name] = template.version

    def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Retrieve a template by name and optional version (defaults to latest)."""
        versions = self._templates.get(name)
        if not versions:
            raise KeyError(f"Prompt template '{name}' is not registered.")
        target_version = version or self._latest_version[name]
        if target_version not in versions:
            raise KeyError(
                f"Version '{target_version}' not found for prompt template '{name}'."
            )
        return versions[target_version]

    def list_versions(self, name: str) -> list[str]:
        """Return all registered versions for a template name in insertion order."""
        versions = self._templates.get(name)
        if not versions:
            return []
        return list(versions.keys())

    def list_templates(self) -> list[str]:
        """Return all registered template names."""
        return list(self._templates.keys())

    def _register_defaults(self) -> None:
        self.register(
            PromptTemplate(
                name="qa",
                version="1.0",
                system_template=(
                    "You are a concise, accurate assistant. "
                    "Answer using only verified facts from the provided context."
                ),
                user_template="Context:\n{context}\n\nQuestion: {question}",
                description="Context-grounded question answering template",
            )
        )
        self.register(
            PromptTemplate(
                name="classify",
                version="1.0",
                system_template=(
                    "Classify the text into exactly one of these labels: {allowed_labels}. "
                    "Provide confidence in [0, 1] and concise reasoning."
                ),
                user_template="{text}",
                description="Single-label text classification template",
            )
        )
        self.register(
            PromptTemplate(
                name="summarize",
                version="1.0",
                system_template=(
                    "Summarize the text concisely and extract at most {max_bullets} "
                    "key points."
                ),
                user_template="{text}",
                description="Concise text summarization template",
            )
        )
        self.register(
            PromptTemplate(
                name="conversation_summary",
                version="1.0",
                system_template=(
                    "You are a conversation memory compressor. Summarize the earlier "
                    "conversation turns into a concise factual brief preserving user "
                    "goals, key constraints, decisions, and named entities."
                ),
                user_template="Earlier turns to summarize:\n{transcript}",
                description="Summarizes older conversation turns to save context budget",
            )
        )
