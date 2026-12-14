"""Filtered tile detections are the input to pre-align checkpoints."""

import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.run_inference import prepare_alignment_inputs


COLUMNS = ["slice_name", "x1", "y1", "x2", "y2", "class", "score", "mean", "z"]


class PipelineFilterInputTests(unittest.TestCase):
    def test_prefilter_removes_loose_detections_and_refreshes_changed_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "1_2d_raw"
            filtered = Path(tmp) / "2_2d_filtered"
            raw.mkdir()
            source = raw / "tile_a_GFP_result.csv"
            rows = [
                ["z1", 0, 0, 10, 10, "neuron", .2, 50, 1],
                ["z1", 20, 20, 30, 30, "neuron", .9, 50, 1],
            ]
            pd.DataFrame(rows, columns=COLUMNS).to_csv(source, index=False)
            channel = {"id": "GFP", "type": "soma", "model": "yolo"}
            config = {
                "channels_routing": [channel],
                "detection_params": {"yolo": {"score_min": .5}},
            }
            prepare_alignment_inputs(config, ["tile_a"], [channel], str(raw), str(filtered))
            target = filtered / source.name
            self.assertEqual(pd.read_csv(target).score.tolist(), [.9])
            self.assertEqual(len(pd.read_csv(source)), 2)
            rejected = filtered / 'tile_a_GFP_rejected.csv'
            manifest = filtered / 'tile_a_GFP_filter_manifest.json'
            self.assertTrue(manifest.is_file())
            self.assertEqual(len(pd.read_csv(rejected)), 1)
            rejected.write_text('broken\n', encoding='utf-8')
            prepare_alignment_inputs(config, ['tile_a'], [channel],
                                     str(raw), str(filtered))
            self.assertEqual(len(pd.read_csv(rejected)), 1)

            rows[0][6] = .8
            pd.DataFrame(rows, columns=COLUMNS).to_csv(source, index=False)
            newer = os.path.getmtime(target) + 10
            os.utime(source, (newer, newer))
            prepare_alignment_inputs(config, ["tile_a"], [channel], str(raw), str(filtered))
            self.assertEqual(pd.read_csv(target).score.tolist(), [.8, .9])
            config["detection_params"]["yolo"]["score_min"] = .85
            prepare_alignment_inputs(config, ["tile_a"], [channel], str(raw), str(filtered))
            self.assertEqual(pd.read_csv(target).score.tolist(), [.9])


if __name__ == "__main__":
    unittest.main()
