"""
Validation tools for Python and D3.js (HTML/JS) scripts.
"""

from __future__ import annotations

import ast
from typing import List, Optional

from pydantic import BaseModel, Field


class ValidationError(BaseModel):
    line: Optional[int] = None
    column: Optional[int] = None
    message: str


class ValidationResult(BaseModel):
    passed: bool
    errors: List[ValidationError] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


def validate_python(code: str) -> ValidationResult:
    """
    Validates Python code using the standard library `ast` module.
    """
    errors = []
    # 1. Parse AST
    try:
        parsed = ast.parse(code, mode="exec")
        
        has_content = False
        for node in parsed.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node.value.value is Ellipsis:
                continue
            if isinstance(node, ast.Pass):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue # ignore docstrings
            has_content = True
            
        if not has_content:
            errors.append(
                ValidationError(
                    message="Syntax Error: Code is empty, contains only comments, or is just a placeholder (like `...`). A substantive python script is required."
                )
            )
    except SyntaxError as e:
        errors.append(
            ValidationError(
                line=e.lineno,
                column=e.offset,
                message=f"Syntax Error: {e.msg}"
            )
        )
    
    # Check for markdown fences if it failed or passed (they shouldn't be there)
    if code.strip().startswith("```"):
        errors.append(
            ValidationError(
                message="Code contains markdown fences (```). Expected raw python code."
            )
        )

    return ValidationResult(
        passed=len(errors) == 0,
        errors=errors
    )


def validate_d3js(code: str) -> ValidationResult:
    """
    Validates D3.js (HTML) structure.
    Currently applies basic structural checks.
    """
    errors = []
    warnings = []

    lower_code = code.lower()

    if "<html" not in lower_code:
        errors.append(ValidationError(message="Missing <html> tag."))
    if "<body" not in lower_code:
        errors.append(ValidationError(message="Missing <body> tag."))
    if "<script" not in lower_code:
        errors.append(ValidationError(message="Missing <script> tag."))
    
    if "d3.v" not in lower_code and "d3js.org" not in lower_code:
        warnings.append("D3.js library script inclusion not found.")

    if code.strip().startswith("```"):
        errors.append(
            ValidationError(
                message="Code contains markdown fences (```). Expected raw HTML code."
            )
        )

    return ValidationResult(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings
    )
