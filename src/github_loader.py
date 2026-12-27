from git import Repo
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
        raise FileExistsError("Repository already exists")

    repo_path.parent.mkdir(parents=True, exist_ok = True)

    clone_url = f"https://github.com/{owner}/{repo_name}.git"

    Repo.clone_from(clone_url, repo_path, depth=1)

    return repo_path