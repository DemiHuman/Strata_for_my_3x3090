#!/usr/bin/env python3
"""The local engine path: the opt-in signature skip and the manifest rewrite."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import install_local_engine as ile            # noqa: E402
from strata_control import engine_component, signing   # noqa: E402


class LocalEngineOptIn(unittest.TestCase):
    def test_the_variable_is_read_in_the_obvious_spellings(self):
        for value in ("1", "yes", "TRUE", "on"):
            with mock.patch.dict(os.environ, {signing.ENV_LOCAL_ENGINE: value}):
                self.assertTrue(signing.local_engine_allowed(), value)
        for value in ("", "0", "no", "off"):
            with mock.patch.dict(os.environ, {signing.ENV_LOCAL_ENGINE: value}):
                self.assertFalse(signing.local_engine_allowed(), value)

    def test_with_the_variable_the_verifier_says_so_and_does_not_check(self):
        signing._LOCAL_ENGINE_SAID.clear()
        with mock.patch.dict(os.environ, {signing.ENV_LOCAL_ENGINE: "1"}), \
             mock.patch.object(engine_component, "register_signature_verifier") as reg, \
             mock.patch("sys.stderr") as err:
            signing.install_component_verifier({})
            verifier = reg.call_args[0][0]
            verifier(b"payload", {"alg": "ed25519", "key_id": "nobody", "value": ""}, mock.Mock(name="q4_lite"))
            self.assertIn("is not checked", err.write.call_args[0][0])

    def test_without_the_variable_an_unknown_key_is_refused(self):
        with mock.patch.dict(os.environ, {signing.ENV_LOCAL_ENGINE: ""}), \
             mock.patch.object(engine_component, "register_signature_verifier") as reg:
            signing.install_component_verifier({})
            verifier = reg.call_args[0][0]
            with self.assertRaises(engine_component.IntegrityProblem):
                verifier(b"payload", {"alg": "ed25519", "key_id": "nobody", "value": ""}, mock.Mock(name="q4_lite"))


class InstallerRewritesTheManifest(unittest.TestCase):
    def _tree(self, root: Path) -> Path:
        d = root / "components" / "shapes" / "q4_lite" / "engine" / "0.1.75.1-linux-x86_64-cuda"
        d.mkdir(parents=True)
        (d / "strata").write_bytes(b"old binary")
        (d / "engine-component.json").write_text(json.dumps({
            "entrypoint": "strata", "version": "0.1.75.1",
            "files": [{"path": "strata", "sha256": "0" * 64, "bytes": 10}],
        }), encoding="utf-8")
        return d

    def test_the_binary_lands_and_the_entry_matches_it(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = self._tree(root)
            new = root / "built-strata"
            new.write_bytes(b"new binary with different bytes")
            out = ile.install(new, home=root, shape="q4_lite", quiet=True)
            self.assertEqual((d / "strata").read_bytes(), new.read_bytes())
            self.assertTrue((d / "strata.orig").is_file())
            manifest = json.loads((d / "engine-component.json").read_text(encoding="utf-8"))
            entry = next(f for f in manifest["files"] if f["path"] == "strata")
            self.assertEqual(entry["bytes"], len(new.read_bytes()))
            self.assertEqual(entry["sha256"], ile.sha256_of(d / "strata"))
            self.assertEqual(out["sha256"], entry["sha256"])

    def test_no_installed_shape_is_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(SystemExit):
                ile.install(Path(td) / "nope", home=Path(td), shape="q4_lite", quiet=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
