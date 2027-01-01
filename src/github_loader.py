"""Validate GitHub URLs and reuse verified shallow clones."""

import os
import re
from configparser import Error as ConfigError
from pathlib import Path
from urllib.parse import urlsplit

from git import GitCommandError, InvalidGitRepositoryError, NoSuchPathError, Repo

from src.config import REPOSITORIES_DIR


REPOSITORY_ERRORS = (
    InvalidGitRepositoryError, NoSuchPathError, GitCommandError,
    OSError, ConfigError, ValueError,
)


def extract_repo_info(repo_url: str) -> tuple[str, str]:
    """Parse an HTTPS GitHub repository URL into safe path components."""
    if not isinstance(repo_url, str) or not repo_url.isprintable() or " " in repo_url:
        raise ValueError("Expected a GitHub URL without whitespace or controls.")

    parsed = urlsplit(repo_url)
    if parsed.scheme != "https" or parsed.netloc.lower() != "github.com":
        raise ValueError("Use an HTTPS URL on github.com.")
    if "?" in repo_url or "#" in repo_url:
        raise ValueError("Use the repository URL without a query or fragment.")

    parts = parsed.path.removesuffix("/").split("/")
    if len(parts) != 3 or parts[0]:
        raise ValueError("Expected https://github.com/owner/repository.")

    _, owner, name = parts
    name = name.removesuffix(".git")
    if not re.fullmatch(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", owner):
        raise ValueError("Invalid GitHub owner.")
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", name) or name in {".", ".."}:
        raise ValueError("Invalid repository name.")
    if os.name == "nt" and (os.path.isreserved(owner) or os.path.isreserved(name)):
        raise ValueError("Invalid Windows directory name.")
    return owner, name


def repository_key(url: str) -> tuple[str, str]:
    """Use GitHub's case-insensitive identity for cache paths and chunk IDs."""
    owner, name = extract_repo_info(url)
    return owner.lower(), name.lower()


def is_valid_repository(repo_path: str | Path) -> bool:
    """Require a non-bare working tree with a valid HEAD."""
    try:
        with Repo(repo_path) as repo:
            return not repo.bare and repo.head.is_valid()
    except REPOSITORY_ERRORS:
        return False


def is_same_repository(repo_path: str | Path, repo_url: str) -> bool:
    """Check the actual origin without fetching from it."""
    requested = repository_key(repo_url)
    try:
        with Repo(repo_path) as repo:
            if "origin" not in repo.remotes:
                return False
            origin = next(repo.remotes.origin.urls, None)
            return origin is not None and repository_key(origin) == requested
    except REPOSITORY_ERRORS:
        return False


def clone_repository(repo_url: str) -> Path:
    """Clone once, refusing to overwrite invalid or unrelated cached data."""
    owner, name = repository_key(repo_url)
    path = REPOSITORIES_DIR / owner / name
    for directory in (REPOSITORIES_DIR, path.parent, path):
        if directory.is_symlink() or directory.is_junction():
            raise ValueError(f"Refusing linked cache directory: {directory}")

    if path.exists():
        if not path.is_dir() or not is_valid_repository(path):
            raise FileExistsError(f"Invalid Git repository at {path}")
        if not is_same_repository(path, repo_url):
            raise FileExistsError(f"Repository origin mismatch at {path}")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        Repo.clone_from(f"https://github.com/{owner}/{name}.git", path, depth=1).close()
    except GitCommandError as error:
        raise RuntimeError(
            f"Could not clone {owner}/{name}. Check the URL, access and connection."
        ) from error
    return path
