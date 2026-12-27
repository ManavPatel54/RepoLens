from git import Repo
from pathlib import Path

repo_path = Path("repositories/psf/requests")

repo = Repo(repo_path)

print("Working directory:", repo.working_tree_dir)

print("Is bare:", repo.bare)

print("Valid HEAD:", repo.head.is_valid())

print("Remote URL:", repo.remotes.origin.url)

print("Commit ID:", repo.head.commit.hexsha)