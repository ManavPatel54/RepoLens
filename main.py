from src.loader import load_repository
from pathlib import Path

files = load_repository("sample_repo")

for file in files:
    print(file["file_path"])
    print(file["extension"])
    print(file["content"])
    print("------------------------")

print("Total files: " , len(files))