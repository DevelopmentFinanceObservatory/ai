"""Confirm every service module loads from the stripped workspace."""

from importlib import import_module
from pathlib import Path

root = Path.cwd()
count = 0
for source in sorted(
    [root / "evals/src", *root.glob("services/*/src"), *root.glob("packages/*/src")]
):
    paths = sorted(source.rglob("*.py"))
    if not paths:
        raise RuntimeError(f"No source files under {source}")
    for path in paths:
        parts = path.relative_to(source).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        module = import_module(name)
        if not module.__file__ or Path(module.__file__).resolve() != path.resolve():
            raise RuntimeError(f"{name} imported from {module.__file__}, expected {path}")
        count += 1
print(f"Imported {count} stripped source modules")
