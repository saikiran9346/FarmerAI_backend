"""Hardened Python sandbox for code_interpreter tool execution."""

import ast
import os
import subprocess
import sys
import tempfile
from typing import Set

_ALLOWED_IMPORTS: Set[str] = {"math"}

_FORBIDDEN_CALLS: Set[str] = {
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "dir",
    "eval",
    "exec",
    "exit",
    "getattr",
    "globals",
    "input",
    "locals",
    "open",
    "quit",
    "setattr",
    "vars",
}


class SandboxSecurityError(ValueError):
    """Raised when submitted Python code violates sandbox AST rules."""


def validate_code_ast(code: str) -> None:
    """Validate Python source with an AST allowlist before subprocess execution."""
    if not code or not code.strip():
        raise SandboxSecurityError("Empty code snippet.")
    if len(code) > 8000:
        raise SandboxSecurityError("Code exceeds maximum length of 8000 characters.")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxSecurityError(f"Syntax error: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in _ALLOWED_IMPORTS:
                    raise SandboxSecurityError(f"Import '{alias.name}' is not allowed in sandbox.")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in _ALLOWED_IMPORTS:
                raise SandboxSecurityError(f"Import from '{node.module}' is not allowed in sandbox.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxSecurityError(f"Access to private/dunder attribute '{node.attr}' is forbidden.")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in _FORBIDDEN_CALLS:
                raise SandboxSecurityError(f"Identifier '{node.id}' is not allowed in sandbox.")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_CALLS:
                raise SandboxSecurityError(f"Call to '{node.func.id}()' is not allowed in sandbox.")


def execute_python_safely(code: str, timeout_seconds: float = 5.0) -> str:
    """Validate and execute arithmetic/financial Python code in an isolated subprocess."""
    try:
        validate_code_ast(code)
    except SandboxSecurityError as sec_err:
        return f"Code execution blocked by sandbox policy: {sec_err}"

    # Run in isolated Python mode (-I) with an empty env so host secrets never leak.
    wrapper = (
        "import math\n"
        f"{code}\n"
    )

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", wrapper],
                cwd=tmpdir,
                env={},
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()

        if proc.returncode != 0:
            err_msg = stderr or f"Process exited with code {proc.returncode}"
            return f"Code execution error: {err_msg[:1000]}"

        output = stdout if stdout else "Code executed successfully."
        return output[:4000]
    except subprocess.TimeoutExpired:
        return f"Code execution timed out after {timeout_seconds}s."
    except Exception as exc:
        return f"Code execution error: {exc}"
