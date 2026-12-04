"""Prove that a commit changed only docstrings in src/: for every src/*.py that differs between two commits, the AST
with every docstring removed must be identical.

python -I tools/src_docstrings_only.py <base commit> [<new commit>, default HEAD, or --worktree]
Prints "src changes: docstrings only (N files, AST-equal)" and exits 0, or names the files that differ and exits 1.
"""
import ast
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], check=True, capture_output=True, text=True).stdout


def stripped(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def main():
    base = sys.argv[1]
    new = sys.argv[2] if len(sys.argv) > 2 else "HEAD"
    wt = new == "--worktree"
    changed = [p for p in (git("diff", "--name-only", base, "--", "src") if wt else git("diff", "--name-only", base, new, "--", "src")).split() if p]
    other = [p for p in changed if not p.endswith(".py")]
    bad = list(other)
    py = [p for p in changed if p.endswith(".py")]
    for p in py:
        now = (REPO / p).read_text() if wt else git("show", f"{new}:{p}")
        if stripped(git("show", f"{base}:{p}")) != stripped(now):
            bad.append(p)
    if bad:
        print(f"src changes: NOT docstrings only: {', '.join(bad)}")
        return 1
    print(f"src changes: docstrings only ({len(py)} files, AST-equal)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
