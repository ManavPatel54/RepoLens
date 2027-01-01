"""Exercise CLI validation without a network connection or model."""

import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import main


class MainTests(unittest.TestCase):
    def setUp(self):
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.model = self.enterContext(patch.object(main, "get_model"))
        self.clone = self.enterContext(patch.object(main, "clone_repository"))

    def test_bad_arguments_stop_before_clone(self):
        for args in (["invalid-url"], ["--query", "  "]):
            with patch.object(sys, "argv", ["main.py", *args]):
                with self.assertRaises(SystemExit) as failure:
                    main.main()
                self.assertNotEqual(failure.exception.code, 0)
        self.clone.assert_not_called()
        self.model.assert_not_called()

    def test_no_source_skips_model(self):
        with patch.object(sys, "argv", ["main.py"]):
            for files in ([], [{"content": "  "}]):
                with patch.object(main, "load_repository", return_value=files):
                    with self.assertRaises(SystemExit) as failure:
                        main.main()
                    self.assertEqual(failure.exception.code, 1)
        self.assertIn("No nonblank supported source files", self.errors.getvalue())
        self.model.assert_not_called()
