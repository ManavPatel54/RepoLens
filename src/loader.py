from pathlib import Path
from src.config import ALLOWED_EXTENSIONS, IGNORED_DIRECTORIES

def read_file(file_path):
    try :
        with open(file_path, "r", encoding = "utf-8") as file:
            return file.read()
    except (PermissionError,  FileNotFoundError, UnicodeDecodeError) :
        return None

def load_repository(repo_path):
    root = Path(repo_path)

    allfiles_data = []

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        if not path.suffix.lower() in ALLOWED_EXTENSIONS:
            continue

        if any(part.lower() in IGNORED_DIRECTORIES 
               for part in path.relative_to(root).parts[:-1]):
            continue

        content = read_file(path)

        if content is None: 
            continue

        data = {
            "file_path" : path.relative_to(root).as_posix(),
            "extension" : path.suffix,
            "content" : content
            }

        allfiles_data.append(data)

    return allfiles_data

