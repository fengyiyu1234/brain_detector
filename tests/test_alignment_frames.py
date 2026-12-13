"""Alignment reference and stitching reference may be different channels."""

import tempfile
import unittest
from pathlib import Path

from src.core.point_cloud_aligner import (
    resolve_align_settings,
    validate_alignment_frame, validate_stitching_xml_frame,
    validate_cached_geometry,
)


class AlignmentFrameTests(unittest.TestCase):
    def setUp(self):
        self.routing = [
            {"id": "GFP", "type": "soma"},
            {"id": "RFP", "type": "soma"},
            {"id": "Olig2", "type": "tf"},
            {"id": "Sox9", "type": "tf"},
        ]

    def _settings(self, reference, frame):
        config = {
            "pre_align_params": {"reference_channel": reference,
                                 "tf_align_mode": "direct"},
            "stitching_reference_channel": frame,
            "detection_params": {},
        }
        return resolve_align_settings(config, self.routing)


    def test_existing_cache_rejects_reference_or_xml_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            align = root / "3_2d_aligned"
            align.mkdir(parents=True)
            (align / "tile_a_offsets.json").write_text("{}", encoding="utf-8")
            global_dir = root / "5_2d_global"
            global_dir.mkdir()
            (global_dir / "GFP_2d_global.csv").touch()
            previous = {
                "channels_routing": self.routing,
                "pre_align_params": {"reference_channel": "GFP"},
                "paths": {"pATHXML": "/some/xml_merging_Olig2.xml"},
            }
            current = {
                **previous,
                "stitching_reference_channel": "Olig2",
            }
            validate_cached_geometry(
                previous, current, tmp, self._settings("GFP", "Olig2"))
            with self.assertRaisesRegex(ValueError, "Alignment reference changed"):
                validate_cached_geometry(
                    previous, current, tmp, self._settings("RFP", "Olig2"))
            changed_xml = {
                **current,
                "paths": {"pATHXML": "/other/xml_merging_Olig2.xml"},
            }
            with self.assertRaisesRegex(ValueError, "Stitching geometry"):
                validate_cached_geometry(
                    previous, changed_xml, tmp, self._settings("GFP", "Olig2"))
    def test_named_xml_must_match_stitching_frame(self):
        validate_stitching_xml_frame("xml_merging_Olig2.xml", "Olig2")
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_stitching_xml_frame("xml_merging_RFP.xml", "Olig2")


if __name__ == "__main__":
    unittest.main()