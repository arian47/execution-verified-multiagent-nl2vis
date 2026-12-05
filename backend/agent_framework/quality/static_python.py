"""
AST-based static checks: undefined names and obvious missing imports (library-agnostic).
"""

from __future__ import annotations

import ast
import builtins
from typing import List, Set, Tuple

from agent_framework.quality.taxonomy import (
    STRUCTURAL_MISSING_IMPORT,
    STRUCTURAL_UNDEFINED_NAME,
)

_BUILTIN_NAMES: Set[str] = set(dir(builtins))

_COMMON_IMPORT_ALIASES = {
    "pd": "import pandas as pd",
    "np": "import numpy as np",
    "plt": "import matplotlib.pyplot as plt",
    "px": "import plotly.express as px",
    "go": "import plotly.graph_objects as go",
    "sns": "import seaborn as sns",
}


class _Scope:
    def __init__(self, parent: "_Scope | None" = None) -> None:
        self.parent = parent
        self.names: Set[str] = set()

    def defines(self, name: str) -> bool:
        scope: _Scope | None = self
        while scope is not None:
            if name in scope.names:
                return True
            scope = scope.parent
        return False

    def add(self, name: str) -> None:
        self.names.add(name)


class _UndefinedNameVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.scope = _Scope()
        self.undefined: List[Tuple[int, str]] = []

    def _bind(self, name: str) -> None:
        self.scope.add(name)

    def _check_load(self, node: ast.Name) -> None:
        if not isinstance(node.ctx, ast.Load):
            return
        if node.id in _BUILTIN_NAMES:
            return
        if self.scope.defines(node.id):
            return
        self.undefined.append((node.lineno, node.id))

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            self._bind(bound)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                continue
            self._bind(alias.asname or alias.name)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._bind_targets(target)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.target is not None:
            self._bind_targets(node.target)
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self._bind_targets(node.target)
        self.generic_visit(node)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            if item.optional_vars is not None:
                self._bind_targets(item.optional_vars)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        child = _Scope(self.scope)
        if node.name:
            child.add(node.name)
        old = self.scope
        self.scope = child
        for stmt in node.body:
            self.visit(stmt)
        self.scope = old

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._bind(node.name)
        child = _Scope(self.scope)
        old = self.scope
        self.scope = child
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            child.add(arg.arg)
        if node.args.vararg:
            child.add(node.args.vararg.arg)
        if node.args.kwarg:
            child.add(node.args.kwarg.arg)
        for d in node.args.defaults + node.args.kw_defaults:
            if d is not None:
                self.visit(d)
        for stmt in node.body:
            self.visit(stmt)
        self.scope = old

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)  # type: ignore[arg-type]

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._bind(node.name)
        child = _Scope(self.scope)
        old = self.scope
        self.scope = child
        for stmt in node.body:
            self.visit(stmt)
        self.scope = old

    def visit_Lambda(self, node: ast.Lambda) -> None:
        child = _Scope(self.scope)
        old = self.scope
        self.scope = child
        for arg in node.args.args:
            child.add(arg.arg)
        self.visit(node.body)
        self.scope = old

    def _visit_comprehension(self, comp: ast.comprehension) -> None:
        self._bind_targets(comp.target)
        self.visit(comp.iter)
        for if_clause in comp.ifs:
            self.visit(if_clause)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        for comp in node.generators:
            self._visit_comprehension(comp)
        self.visit(node.elt)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        for comp in node.generators:
            self._visit_comprehension(comp)
        self.visit(node.elt)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        for comp in node.generators:
            self._visit_comprehension(comp)
        self.visit(node.elt)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        for comp in node.generators:
            self._visit_comprehension(comp)
        self.visit(node.key)
        self.visit(node.value)

    def visit_Name(self, node: ast.Name) -> None:
        self._check_load(node)

    def _bind_targets(self, target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            self._bind(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._bind_targets(elt)
        elif isinstance(target, ast.Starred):
            self._bind_targets(target.value)


def check_python_undefined_names(source: str) -> Tuple[bool, str, str]:
    """
    Returns (ok, failure_code, message).
    """
    text = (source or "").strip()
    if not text:
        return True, "", ""

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return True, "", ""

    visitor = _UndefinedNameVisitor()
    visitor.visit(tree)
    if not visitor.undefined:
        return True, "", ""

    seen: Set[str] = set()
    ordered: List[str] = []
    for _line, name in sorted(visitor.undefined, key=lambda x: x[0]):
        if name in seen:
            continue
        seen.add(name)
        ordered.append(name)

    missing_import_hints = [
        _COMMON_IMPORT_ALIASES[n]
        for n in ordered
        if n in _COMMON_IMPORT_ALIASES
    ]
    if missing_import_hints:
        hint = "; ".join(missing_import_hints[:4])
        return (
            False,
            STRUCTURAL_MISSING_IMPORT,
            f"Undefined name(s): {', '.join(ordered[:8])}. Add imports at top, e.g. {hint}.",
        )

    return (
        False,
        STRUCTURAL_UNDEFINED_NAME,
        f"Undefined name(s) before execution: {', '.join(ordered[:8])}. "
        "Regenerate the complete file with all imports and definitions.",
    )
