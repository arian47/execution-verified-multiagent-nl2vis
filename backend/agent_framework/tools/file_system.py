"""
AST-aware file system operations.
In-memory virtual filesystem for worker outputs (replaces legacy patch file I/O).
"""

import ast
from typing import Dict, Optional, Tuple

from agent_framework.agents.base_agent import CodeDiff


class MergeResult:
    def __init__(self, success: bool, merged_code: str, conflicts: list[str] = None):
        self.success = success
        self.merged_code = merged_code
        self.conflicts = conflicts or []


def apply_diff(filepath: str, original_content: str, diff: CodeDiff) -> MergeResult:
    """
    Applies a CodeDiff to the original content.
    Uses exact string replacement for now. More complex AST merge goes in Synthesizer.
    """
    if diff.search_block == "":
        # Full replace
        return MergeResult(success=True, merged_code=diff.replace_block)

    if diff.search_block not in original_content:
        return MergeResult(
            success=False,
            merged_code=original_content,
            conflicts=["Search block not found in target file content."]
        )

    # Perform replace
    merged_code = original_content.replace(diff.search_block, diff.replace_block)
    return MergeResult(success=True, merged_code=merged_code)


def read_ast_block(content: str, block_id: str, language: str) -> str:
    """
    Extracts a specific function or class by name using the `ast` module for Python.
    Fallback to string content for unsupported languages.
    """
    if language != "python":
        return content

    try:
        tree = ast.parse(content)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == block_id:
                    return ast.unparse(node)
    except SyntaxError:
        pass
    return ""


def write_ast_block(content: str, block_id: str, new_block: str, language: str) -> str:
    """
    Replaces a specific function or class cleanly using AST insertion for Python.
    """
    if language != "python":
        return content

    try:
        new_node_tree = ast.parse(new_block)
        if not new_node_tree.body:
            return content
        new_node = new_node_tree.body[0]

        tree = ast.parse(content)
        
        for i, node in enumerate(tree.body):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == block_id:
                    tree.body[i] = new_node
                    return ast.unparse(tree)
                    
        # If not found, append it
        tree.body.append(new_node)
        return ast.unparse(tree)

    except SyntaxError:
        pass

    return content

