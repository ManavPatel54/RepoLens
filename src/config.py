"""Defaults shared by the CLI, repository loaders and retrieval pipeline."""

from pathlib import Path

REPOSITORIES_DIR = Path(__file__).resolve().parents[1] / "repositories"
ALLOWED_EXTENSIONS = {
    ".py", ".cpp", ".c", ".h", ".hpp",
    ".java", ".js", ".jsx", ".ts", ".tsx",
    ".html", ".css", ".sql", ".md", ".txt",
}
IGNORED_DIRECTORIES = {
    "node_modules", "venv", ".venv", ".git", "__pycache__",
    "dist", "build", ".idea", ".vscode",
}

MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 32
OVERLAP_LINES = 5
TOP_K = 3
DEFAULT_REPO_URL = "https://github.com/psf/requests"
DEFAULT_QUERY = "How does Requests add HTTP Basic authentication to a request?"
