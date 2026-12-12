"""Regression tests verifying the Track B GotenNet warm-start checkpoint fix."""

from __future__ import annotations

import ast
import os
import unittest


class TestGotenCheckpointFix(unittest.TestCase):
    def test_goten_loader_uses_inner_gotennet_not_wrapper(self) -> None:
        """Ensure load_goten_backbone calls GotenNet.load_from_checkpoint (not GotenNetWrapper)."""
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        goten_track_path = os.path.join(repo_root, "src", "chemfix", "models", "goten.py")
        with open(goten_track_path, encoding="utf-8") as fh:
            source = fh.read()

        tree = ast.parse(source)
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        self.assertNotIn("GotenNetWrapper", names)
        self.assertNotIn("GotenNetWrapper", imported)
        self.assertIn("GotenNet.load_from_checkpoint", source)

    def test_vendor_gotennet_load_from_checkpoint_sanitizes_config(self) -> None:
        """Ensure vendor GotenNet.load_from_checkpoint pops max_num_neighbors and resolves cutoff_fn."""
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        vendor_path = os.path.join(
            repo_root,
            "vendor",
            "gotennet",
            "gotennet",
            "models",
            "representation",
            "gotennet.py",
        )
        with open(vendor_path, encoding="utf-8") as fh:
            source = fh.read()

        tree = ast.parse(source)
        found_method = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "load_from_checkpoint":
                found_method = True
                method_src = ast.get_source_segment(source, node) or ""
                self.assertIn('pop("max_num_neighbors", None)', method_src)
                self.assertIn("CosineCutoff", method_src)
                self.assertIn("dict(hyper_parameters", method_src)
        self.assertTrue(found_method)


if __name__ == "__main__":
    unittest.main()
