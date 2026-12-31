from git import Repo, InvalidGitRepositoryError, NoSuchPathError, GitCommandError
from urllib.parse import urlparse
import re
from pathlib import Path
import os

def extract_repo_info(repo_url):

    parsed_url = urlparse(repo_url)

    if parsed_url.scheme != "https":
        raise ValueError("Only HTTPS URLs are supported")

    if parsed_url.netloc.lower() != "github.com":
        raise ValueError("Invalid domain")

    path = parsed_url.path.strip("/").removesuffix(".git")

    parts = path.split("/")

    if len(parts) != 2 :
        raise ValueError("Not valid path")

    owner, repo_name = parts

    if not owner or not repo_name:
        raise ValueError("Repository owner and name cannot be empty")

    if (
        owner.startswith("-") 
        or owner.endswith("-") 
        or "--" in owner 
        or not re.fullmatch(r"[a-zA-Z0-9-]+", owner)
    ):
        raise ValueError("Owner name not valid")

    if (
        not re.fullmatch(r"[a-zA-Z0-9._-]+", repo_name) 
        or repo_name in {"." , ".."}
    ):
        raise ValueError("Repository name is invalid")
        

    return owner, repo_name

def is_valid_repository(repo_path):

    try:
        repo = Repo(repo_path)

        return (not repo.bare and repo.head.is_valid())

    except (InvalidGitRepositoryError, NoSuchPathError):
        return False


def repository_key(url):
    owner, repo_name = extract_repo_info(url)

    return owner.lower(), repo_name.lower()

def is_same_repository(repo_path, repo_url):

    requested_key = repository_key(repo_url)

    try :
        repo = Repo(repo_path)

        if "origin" not in repo.remotes:
            return False

        origin_url = repo.remotes.origin.url

        origin_key = repository_key(origin_url)
        requested_key = repository_key(repo_url)

        return origin_key == requested_key

    except (InvalidGitRepositoryError, NoSuchPathError, ValueError):
        return False


def clone_repository(repo_url):

    owner, repo_name = extract_repo_info(repo_url)

    if os.name == "nt" and (
        os.path.isreserved(owner)
        or os.path.isreserved(repo_name)
    ):
        raise ValueError("Invalid Windows directory name")

    base_dir = Path("repositories")

    repo_path = base_dir / owner / repo_name

    if repo_path.exists():

        if not is_valid_repository(repo_path):
            raise FileExistsError(
                f"Invalid Git repository at {repo_path}"
            )

        if not is_same_repository(repo_path, repo_url):
            raise FileExistsError(
                f"Repository origin mismatch at {repo_path}"
            )

        print("Using cached Repository")

        return repo_path

    repo_path.parent.mkdir(parents=True, exist_ok = True)

    clone_url = f"https://github.com/{owner}/{repo_name}.git"

    try:
        Repo.clone_from(clone_url, repo_path, depth=1)

    except GitCommandError as error :
        raise RuntimeError(
            "Failed to clone Repository"
        )from error

    return repo_path