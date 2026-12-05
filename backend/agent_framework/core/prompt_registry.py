"""
Dynamic Prompt Registry — decouples prompt templates from agent logic.

Provides:
    - PromptTemplate: Pydantic model for typed, versioned prompt definitions
    - PromptRegistry: Thread-safe registry with auto-detection of legacy templates,
      runtime hot-swap, and language-scoped lookups

Legacy compatibility:
    On initialization, ``load_legacy_prompts()`` auto-discovers and registers all
    prompt templates from the existing ``agentic/prompts/sequence/`` and
    ``agentic/prompts/codegen/`` directories, so the new framework can render any
    legacy prompt without modifications to agent code.
"""

from __future__ import annotations

import importlib
import logging
import re
import threading
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
#  PromptTemplate — typed, versioned prompt definition
# ─────────────────────────────────────────────────────────────────────

# Matches Python format-string variables like {goal} but NOT escaped {{ }}
_VAR_RE = re.compile(r"(?<!\{)\{([a-zA-Z_][a-zA-Z0-9_]*)\}(?!\})")


class PromptTemplate(BaseModel):
    """
    A single prompt template with metadata for registry lookup.

    Attributes:
        name: Unique registry key (e.g. "logic_implementer_full_file")
        template: The format-string body containing {variable} placeholders
        variables: Auto-detected or explicit list of expected variable names
        language_scope: Which target language(s) this template applies to
        phase: Pipeline phase where this template is used
        version: Monotonically increasing version for hot-swap tracking
        source: Where this template was loaded from (for diagnostics)
        description: Optional human-readable description
    """

    name: str
    template: str
    variables: list[str] = Field(default_factory=list)
    language_scope: str = "both"  # "python" | "javascript" | "both"
    phase: str = "generation"  # "planning" | "probing" | "generation" | "evaluation" | "synthesis" | "routing" | "styling"
    version: int = 1
    source: str = ""  # e.g. "legacy:sequence/planner_agent_prompt.py:PLANNER_PROMPT"
    description: str = ""

    def model_post_init(self, __context: Any) -> None:
        """Auto-detect variables from template if not explicitly provided."""
        if not self.variables and self.template:
            self.variables = sorted(set(_VAR_RE.findall(self.template)))


# ─────────────────────────────────────────────────────────────────────
#  PromptRegistry — thread-safe, hot-swappable registry
# ─────────────────────────────────────────────────────────────────────

class PromptRegistry:
    """
    Central registry for all prompt templates in the framework.

    Thread-safe for concurrent reads (during Worker execution) and writes
    (during dynamic registration or hot-swap).

    Usage::

        registry = PromptRegistry()
        registry.load_legacy_prompts()  # auto-register all existing templates

        # Register a new template
        registry.register(PromptTemplate(
            name="my_custom_prompt",
            template="Generate {language} code for: {goal}",
            phase="generation",
        ))

        # Render a template
        rendered = registry.render("my_custom_prompt", language="python", goal="bar chart")

        # Hot-swap a template at runtime
        registry.override("my_custom_prompt", "New template for {goal}")
    """

    def __init__(self) -> None:
        self._templates: dict[str, PromptTemplate] = {}
        self._lock = threading.RLock()

    def register(self, template: PromptTemplate) -> None:
        """
        Register a prompt template.

        If a template with the same name exists, the new one must have a higher
        version number; otherwise a warning is logged and the registration is skipped.
        """
        with self._lock:
            existing = self._templates.get(template.name)
            if existing and existing.version >= template.version:
                logger.warning(
                    "Skipping registration of '%s' v%d — existing v%d is same or newer",
                    template.name,
                    template.version,
                    existing.version,
                )
                return
            self._templates[template.name] = template
            logger.debug(
                "Registered prompt '%s' v%d (%s, phase=%s, vars=%s)",
                template.name,
                template.version,
                template.source or "dynamic",
                template.phase,
                template.variables,
            )

    def get(self, name: str, *, language: str = "both") -> PromptTemplate:
        """
        Retrieve a prompt template by name.

        Optionally filters by language scope — returns exact match or 'both' scope.

        Raises:
            KeyError: If no template matches.
        """
        with self._lock:
            template = self._templates.get(name)
            if template is None:
                available = ", ".join(sorted(self._templates.keys()))
                raise KeyError(
                    f"Prompt template '{name}' not found. "
                    f"Available: [{available}]"
                )
            if language != "both" and template.language_scope not in (language, "both"):
                raise KeyError(
                    f"Prompt template '{name}' has language_scope='{template.language_scope}', "
                    f"requested '{language}'"
                )
            return template

    def render(self, template_name: str, /, **kwargs: Any) -> str:
        """
        Render a prompt template with the given variables.

        The ``template_name`` parameter is positional-only (``/``) to avoid
        collisions with template variables like ``{name}``.

        Missing variables are replaced with empty strings and logged as warnings.
        Extra variables are silently ignored.

        Raises:
            KeyError: If the template name is not found.
        """
        template = self.get(template_name)

        # Build a complete kwargs dict with defaults for missing vars
        render_kwargs: dict[str, Any] = {}
        for var in template.variables:
            if var in kwargs:
                render_kwargs[var] = kwargs[var]
            else:
                logger.warning(
                    "Variable '{%s}' missing when rendering '%s' — using empty string",
                    var,
                    template_name,
                )
                render_kwargs[var] = ""

        try:
            rendered = template.template.format(**render_kwargs)
        except (KeyError, IndexError, ValueError) as exc:
            logger.error(
                "Failed to render prompt '%s': %s. kwargs=%s",
                template_name,
                exc,
                list(render_kwargs.keys()),
            )
            # Fallback: return the raw template so the pipeline doesn't crash
            rendered = template.template

        try:
            from agentic.core.reasoning_brevity import append_reasoning_brevity

            return append_reasoning_brevity(rendered, phase=template.phase)
        except ImportError:
            return rendered

    def override(self, name: str, new_template: str, *, bump_version: bool = True) -> None:
        """
        Hot-swap a template's body at runtime without restarting.

        The version is auto-incremented unless bump_version is False.
        """
        with self._lock:
            existing = self._templates.get(name)
            if existing is None:
                raise KeyError(f"Cannot override non-existent template '{name}'")

            new_version = existing.version + 1 if bump_version else existing.version
            updated = existing.model_copy(
                update={
                    "template": new_template,
                    "version": new_version,
                    "variables": sorted(set(_VAR_RE.findall(new_template))),
                }
            )
            self._templates[name] = updated
            logger.info(
                "Hot-swapped prompt '%s' → v%d (vars=%s)",
                name,
                new_version,
                updated.variables,
            )

    def list_templates(
        self,
        *,
        phase: Optional[str] = None,
        language: Optional[str] = None,
    ) -> list[PromptTemplate]:
        """List all registered templates, optionally filtered by phase or language."""
        with self._lock:
            results = list(self._templates.values())
            if phase:
                results = [t for t in results if t.phase == phase]
            if language:
                results = [
                    t for t in results
                    if t.language_scope in (language, "both")
                ]
            return sorted(results, key=lambda t: (t.phase, t.name))

    def has(self, name: str) -> bool:
        """Check if a template is registered."""
        with self._lock:
            return name in self._templates

    @property
    def size(self) -> int:
        """Number of registered templates."""
        with self._lock:
            return len(self._templates)

    # ─────────────────────────────────────────────────────────────────
    #  Legacy Prompt Auto-Discovery
    # ─────────────────────────────────────────────────────────────────

    def load_legacy_prompts(self, prompts_root: Optional[Path] = None) -> int:
        """
        Auto-discover and register all legacy prompt templates.

        Scans:
            - agentic/prompts/sequence/*.py (8 files, ~8 templates)
            - agentic/prompts/codegen/*.py (5 files, ~8 templates)

        Returns the number of templates registered.

        Args:
            prompts_root: Override the root directory for prompt discovery.
                          Defaults to ``backend/agentic/prompts/``.
        """
        if prompts_root is None:
            # Resolve relative to this file → backend/agent_framework/core/prompt_registry.py
            # → ../../agentic/prompts/
            prompts_root = (
                Path(__file__).resolve().parent.parent.parent / "agentic" / "prompts"
            )

        if not prompts_root.is_dir():
            logger.warning(
                "Legacy prompts root not found at %s — skipping auto-registration",
                prompts_root,
            )
            return 0

        count = 0
        for sub_dir in ("sequence", "codegen"):
            dir_path = prompts_root / sub_dir
            if not dir_path.is_dir():
                continue
            for py_file in sorted(dir_path.glob("*.py")):
                if py_file.name.startswith("__"):
                    continue
                n = self._register_from_module(py_file, sub_dir)
                count += n

        logger.info(
            "Legacy prompt auto-registration complete: %d templates from %s",
            count,
            prompts_root,
        )
        return count

    def _register_from_module(self, py_path: Path, sub_dir: str) -> int:
        """
        Import a Python module and register all UPPER_CASE string constants
        that look like prompt templates (contain {variable} patterns).
        """
        module_name = py_path.stem
        count = 0

        try:
            # Build importable module path
            import_path = f"agentic.prompts.{sub_dir}.{module_name}"
            mod = importlib.import_module(import_path)
        except Exception as exc:
            logger.warning(
                "Could not import legacy prompt module %s: %s",
                py_path,
                exc,
            )
            return 0

        for attr_name in dir(mod):
            # Only consider UPPER_CASE names (convention for prompt constants)
            if not attr_name.isupper():
                continue

            value = getattr(mod, attr_name, None)
            if not isinstance(value, str):
                continue

            # Must contain at least one {variable} pattern to be a prompt
            variables = sorted(set(_VAR_RE.findall(value)))
            if not variables:
                continue

            # Derive metadata from naming conventions
            registry_name = self._derive_registry_name(attr_name, module_name)
            phase = self._infer_phase(attr_name, sub_dir)
            language_scope = self._infer_language_scope(attr_name, value)
            source = f"legacy:{sub_dir}/{py_path.name}:{attr_name}"

            template = PromptTemplate(
                name=registry_name,
                template=value,
                variables=variables,
                language_scope=language_scope,
                phase=phase,
                version=1,
                source=source,
                description=f"Auto-registered from {source}",
            )

            self.register(template)
            count += 1

        return count

    @staticmethod
    def _derive_registry_name(attr_name: str, module_name: str) -> str:
        """Convert UPPER_CASE constant name to a clean registry key."""
        # e.g. LOGIC_IMPLEMENTER_FULL_FILE_PROMPT → logic_implementer_full_file
        name = attr_name.lower()
        # Strip common suffixes
        for suffix in ("_prompt", "_system_prompt"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        return name

    @staticmethod
    def _infer_phase(attr_name: str, sub_dir: str) -> str:
        """Infer the pipeline phase from the constant name and directory."""
        name_lower = attr_name.lower()

        if "router" in name_lower:
            return "routing"
        if "planner" in name_lower or "plan_only" in name_lower:
            return "planning"
        if "stylist" in name_lower:
            return "styling"
        if "metadata" in name_lower or "summarizer" in name_lower or "enrich" in name_lower:
            return "probing"
        if "evaluator" in name_lower or "syntax" in name_lower or "dependency" in name_lower:
            return "evaluation"
        if "chat" in name_lower:
            return "generation"
        if "retriever" in name_lower or "goal" in name_lower:
            return "planning"

        # Default by directory
        if sub_dir == "codegen":
            return "generation"
        return "generation"

    @staticmethod
    def _infer_language_scope(attr_name: str, template_body: str) -> str:
        """Infer language scope from template content."""
        name_lower = attr_name.lower()
        body_lower = template_body.lower()

        # Metadata scripts are Python-only
        if "metadata" in name_lower and "script" in name_lower:
            return "python"
        if "metadata_logic" in name_lower:
            return "python"

        # Check body for language specificity
        has_python = "python" in body_lower or "matplotlib" in body_lower or "plt." in body_lower
        has_js = (
            "d3.js" in body_lower
            or "d3js" in body_lower
            or "d3.csv" in body_lower
            or "javascript" in body_lower
        )
        has_html = "html" in body_lower and "doctype" in body_lower

        if has_python and not (has_js or has_html):
            return "python"
        if (has_js or has_html) and not has_python:
            return "javascript"

        return "both"


# ─────────────────────────────────────────────────────────────────────
#  Factory — convenience constructor with legacy auto-load
# ─────────────────────────────────────────────────────────────────────

def create_prompt_registry(*, load_legacy: bool = True) -> PromptRegistry:
    """
    Create a PromptRegistry, optionally pre-loaded with legacy templates.

    Usage::

        registry = create_prompt_registry()
        rendered = registry.render("planner", generated_goal="...", ...)
    """
    registry = PromptRegistry()
    if load_legacy:
        registry.load_legacy_prompts()
    return registry
