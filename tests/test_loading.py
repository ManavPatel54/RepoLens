"""Local filesystem, GitHub URL and cache checks without network access."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from git import GitCommandError, Repo

from src import github_loader as github
from src.loader import load_repository, read_file

URL = "https://github.com/Psf/Requests.git"


class GitHubTests(unittest.TestCase):
    def test_urls_and_normalized_key(self):
        self.assertEqual(github.extract_repo_info(URL + "/"), ("Psf", "Requests"))
        self.assertEqual(github.repository_key(URL), ("psf", "requests"))
        self.assertEqual(
            github.extract_repo_info("https://GitHub.com/a-b/.github"),
            ("a-b", ".github"),
        )

    def test_invalid_urls(self):
        for url in (
            "", None, "http://github.com/a/b", "https://github.com.evil/a/b",
            "https://user@github.com/a/b", "https://github.com/only",
            "https://github.com/a/b/tree/main", "https://github.com/a/b?x=1",
            "https://github.com/a/b#ref", "https://github.com/a/b;params",
            "https://github.com//a/b", "https://github.com/-a/b",
            "https://github.com/a--b/c", "https://github.com/a/..",
            "https://github.com/a/.git", "https://github.com/a/%2e%2e",
            "https://github.com/a/b\nc", "https://github.com/a/b\\c",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                github.extract_repo_info(url)

    @unittest.skipUnless(os.name == "nt", "Windows device names")
    def test_windows_reserved_names(self):
        for path in ("aux/repo", "me/con.txt", "me/name."):
            with self.subTest(path=path), self.assertRaises(ValueError):
                github.extract_repo_info(f"https://github.com/{path}")

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "psf" / "requests"
        self.enterContext(patch.object(github, "REPOSITORIES_DIR", self.root))

    def test_linked_cache_is_rejected_before_clone(self):
        with patch.object(Path, "is_junction", return_value=True):
            with self.assertRaisesRegex(ValueError, "linked cache"):
                github.clone_repository(URL)

    def test_invalid_cache_preserved(self):
        self.path.mkdir(parents=True)
        sentinel = self.path / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with patch.object(Repo, "clone_from") as clone:
            with self.assertRaises(FileExistsError):
                github.clone_repository(URL)
            clone.assert_not_called()
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_unborn_head_and_real_origin(self):
        with Repo.init(self.path) as repo:
            self.assertFalse(github.is_valid_repository(self.path))
            self.assertFalse(github.is_same_repository(self.path, URL))
            repo.create_remote("origin", "https://github.com/psf/requests")
            self.assertTrue(github.is_same_repository(self.path, URL))
            other = "https://github.com/a/b"
            self.assertFalse(github.is_same_repository(self.path, other))

    def test_cache_hit_and_mismatched_origin(self):
        self.path.mkdir(parents=True)
        self.enterContext(patch.object(github, "is_valid_repository", return_value=True))
        with patch.object(Repo, "clone_from") as clone:
            with patch.object(github, "is_same_repository", return_value=True):
                self.assertEqual(github.clone_repository(URL), self.path)
            with patch.object(github, "is_same_repository", return_value=False):
                with self.assertRaises(FileExistsError):
                    github.clone_repository(URL)
            clone.assert_not_called()

    def test_shallow_clone_and_git_error(self):
        with patch.object(Repo, "clone_from") as clone:
            self.assertEqual(github.clone_repository(URL), self.path)
            clone.assert_called_once_with(
                "https://github.com/psf/requests.git", self.path, depth=1
            )
            clone.side_effect = GitCommandError("clone", 1)
            with self.assertRaisesRegex(RuntimeError, "Could not clone"):
                github.clone_repository(URL)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_empty_and_missing_directories(self):
        self.assertEqual(load_repository(self.root), [])
        self.assertIsNone(read_file(self.root / "missing.py"))
        with self.assertRaises(NotADirectoryError):
            load_repository(self.root / "missing")

    def test_filtering_and_exact_content(self):
        for folder in ("src", "node_modules", ".GIT", "VENV", "build"):
            path = self.root / folder
            path.mkdir()
            (path / "test.PY").write_bytes(b"    x\r\n\treturn x\n")
        (self.root / "empty.md").touch()
        (self.root / "bad.py").write_bytes(b"\xff")
        (self.root / "logo.png").touch()
        (self.root / ".env").touch()
        self.assertEqual(load_repository(self.root), [
            {"file_path": "empty.md", "extension": ".md", "content": ""},
            {
                "file_path": "src/test.PY",
                "extension": ".PY",
                "content": "    x\r\n\treturn x\n",
            },
        ])

    def test_linked_files_are_skipped(self):
        (self.root / "link.py").touch()
        with patch.object(Path, "is_symlink", return_value=True):
            self.assertEqual(load_repository(self.root), [])
