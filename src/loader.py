"""Load supported UTF-8 source files without traversing links."""

import os
from pathlib import Path

from src.config import ALLOWED_EXTENSIONS, IGNORED_DIRECTORIES


def read_file(file_path: str | Path) -> str | None:
    """Read text with its original line endings, skipping inaccessible files."""
    try:
        with open(file_path, encoding="utf-8", newline="") as source:
            return source.read()
    except (OSError, UnicodeDecodeError):
        return None


def load_repository(repo_path: str | Path) -> list[dict]:
    """Return files in a stable order with paths relative to the repository."""
    root = Path(repo_path)
    if not root.is_dir():
        raise NotADirectoryError(f"Repository directory not found: {root}")

    files = []
    for directory, subdirs, names in os.walk(root):
        folder = Path(directory)
        # Changing subdirs in place prevents os.walk from entering these trees.
        subdirs[:] = sorted(
            name for name in subdirs
            if name.lower() not in IGNORED_DIRECTORIES
            and not (folder / name).is_symlink()
            and not (folder / name).is_junction()
        )
        for name in sorted(names):
            path = folder / name
            if path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue
            if path.is_symlink() or not path.is_file():
                continue

            content = read_file(path)
            if content is not None:
                files.append({
                    "file_path": path.relative_to(root).as_posix(),
                    "extension": path.suffix,
                    "content": content,
                })
    return files
