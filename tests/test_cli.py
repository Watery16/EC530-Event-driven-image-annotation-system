"""Smoke tests for the argparse CLI."""

from __future__ import annotations

import io
import json
import os
import unittest
from contextlib import redirect_stdout

from image_system.cli import main


class CLISmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["BROKER_MODE"] = "inmemory"
        os.environ["ANNOTATION_STORE"] = "inmemory"
        os.environ["VECTOR_STORE"] = "inmemory"

    def _run(self, *argv: str) -> dict:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(list(argv))
        self.assertEqual(code, 0)
        return json.loads(buffer.getvalue())

    def test_topics_subcommand_prints_registry(self) -> None:
        result = self._run("topics")
        self.assertIn("topics", result)
        self.assertIn("services", result)
        self.assertGreaterEqual(len(result["topics"]), 5)

    def test_demo_subcommand_runs_end_to_end(self) -> None:
        result = self._run("demo")
        self.assertEqual(result["annotation_count"], 4)
        self.assertGreaterEqual(len(result["text_query_cat"]["matches"]), 1)
        self.assertGreaterEqual(len(result["geo_query_boston"]["matches"]), 1)

    def test_query_geo_subcommand(self) -> None:
        result = self._run(
            "query-geo", "--lat", "42.3554", "--lng", "-71.0640",
            "--radius-km", "20", "--top-k", "5",
        )
        self.assertEqual(result["query_type"], "geo")
        self.assertGreaterEqual(len(result["matches"]), 1)


if __name__ == "__main__":
    unittest.main()
