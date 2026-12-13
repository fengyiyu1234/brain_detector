import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd

from src.core import narrow_patch_fix as npf
from src.core.patch_grid import padded_size, patch_origins
from src.core.provenance import file_sha256

DP = {'xsize': 512, 'ysize': 512, 'step': 384, 'tILESIZE': 2048}
RESULT = ['slice_name', 'x1', 'y1', 'x2', 'y2', 'class', 'score', 'mean', 'z', 'detection_id',
          'source_image', 'raw_slice_name', 'raw_z', 'score_type', 'intensity_region',
          'parent_detection_ids']
CAND = ['candidate_id', 'detection_id', 'suppressed_by_detection_id', 'slice_name', 'z',
        'source_image', 'patch_x', 'patch_y', 'x1', 'y1', 'x2', 'y2', 'class', 'score',
        'decision', 'suppression_iou']
SOURCE = '/old/place/640nm/r/T/s1.tif'
# id, patch_x, patch_y, box, score
BOXES = [('regular', 0, 0, (100., 100., 140., 140.), 0.9),
         ('hidden', 1536, 0, (1950., 50., 1990., 90.), 0.5),     # suppressed by 'narrow'
         ('narrow', 1920, 0, (1952., 50., 1992., 90.), 0.8),
         ('alone', 1920, 384, (2000., 500., 2030., 530.), 0.7)]  # seen by the narrow patch only


class GridTest(unittest.TestCase):
    def test_tile_has_no_narrow_window(self):
        self.assertEqual(list(patch_origins(2048, 512, 384)), [0, 384, 768, 1152, 1536])

    def test_full_patches_cover_any_size(self):
        for size in range(100, 2600, 7):
            origins = list(patch_origins(size, 512, 384))
            self.assertEqual(origins[0], 0)
            self.assertGreaterEqual(origins[-1] + 512, size)
            self.assertLessEqual(origins[-1] + 512, max(512, padded_size(size, 512, 384)))


class FixTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.res, self.raw = self.root / 'res', self.root / 'res/1_2d_raw'
        self.images = self.root / 'new/640nm'
        (self.images / 'r/T').mkdir(parents=True)
        self.raw.mkdir(parents=True)
        (self.res / '3_2d_aligned').mkdir()
        self.image = np.random.default_rng(0).integers(0, 4000, (2048, 2048), dtype=np.uint16)
        cv2.imwrite(str(self.images / 'r/T/s1.tif'), self.image)
        self.write()
        self.config = self.root / 'cfg.json'
        self.save_config()

    def save_config(self, **extra):
        self.config.write_text(json.dumps({
            'paths': {'pATHRESULT': str(self.res), 'gfp_dir': str(self.images)},
            'detection_params': DP, **extra,
            'channels_routing': [{'id': 'GFP', 'model': 'yolo', 'dir_key': 'gfp_dir'}]}))

    def write(self, mean_shift=0.0):
        kept = {'regular', 'narrow', 'alone'}
        with open(self.raw / 'T_GFP_candidates.csv', 'w', newline='') as handle:
            w = csv.writer(handle)
            w.writerow(CAND)
            for name, px, py, box, score in BOXES:
                w.writerow(['c_' + name, name if name in kept else '', '' if name in kept else 'narrow',
                            's1', 1, SOURCE, float(px), float(py), *box, 'glia', score,
                            'kept' if name in kept else 'suppressed_nms', '' if name in kept else 0.9])
        with open(self.raw / 'T_GFP_result.csv', 'w', newline='') as handle:
            w = csv.writer(handle)
            w.writerow(RESULT)
            for name, _, _, box, score in sorted(BOXES, key=lambda b: -b[4]):
                if name in kept:
                    w.writerow(['s1', *box, 'glia', score, self.mean(box) + mean_shift, 1, name, SOURCE,
                                's1', 1, 'yolo_confidence', 'raw_rectangle', f'["{name}"]'])
        (self.raw / 'T_GFP_inputs.json').write_text(json.dumps({'images': [], 'rows_written': 3}))

    def mean(self, box):
        x1, y1, x2, y2 = map(int, box)
        return float(self.image[y1:y2, x1:x2].mean())

    def run_fix(self, *extra):
        with mock.patch('sys.argv', ['x', '--config', str(self.config), '--workers', '1', *extra]):
            npf.main()

    def test_check_writes_nothing(self):
        before = sorted((p, p.read_bytes()) for p in self.res.rglob('*') if p.is_file())
        self.run_fix()
        self.assertEqual(before, sorted((p, p.read_bytes()) for p in self.res.rglob('*') if p.is_file()))
        self.assertFalse((self.res / npf.STAGING).exists())

    def test_apply(self):
        old = (self.raw / 'T_GFP_result.csv').read_text().splitlines()
        self.run_fix('--apply')
        out = pd.read_csv(self.raw / 'T_GFP_result.csv')
        self.assertEqual(out.x1.tolist(), [100.0, 1950.0])           # narrow-only box gone, hidden back
        self.assertEqual((self.raw / 'T_GFP_result.csv').read_text().splitlines()[1], old[1])
        self.assertAlmostEqual(out['mean'].iloc[1], self.mean(BOXES[1][3]))
        cand = pd.read_csv(self.raw / 'T_GFP_candidates.csv')
        self.assertEqual(cand.detection_id.tolist(), out.detection_id.tolist())
        self.assertEqual(set(cand.decision), {'kept'})
        info = json.loads((self.raw / 'T_GFP_inputs.json').read_text())
        self.assertEqual(info['rows_written'], 2)
        self.assertEqual(info['output_sha256'], file_sha256(self.raw / 'T_GFP_result.csv'))
        archive = self.res / npf.ARCHIVE
        self.assertEqual((archive / '1_2d_raw/T_GFP_result.csv').read_text().splitlines(), old)
        self.assertTrue((archive / '3_2d_aligned').is_dir())
        self.assertFalse((self.res / npf.STAGING).exists())
        self.run_fix('--apply')                                      # nothing left to do
        self.assertEqual(len(pd.read_csv(self.raw / 'T_GFP_result.csv')), 2)

    def test_interrupted_swap_is_finished(self):
        real, calls = npf.os.replace, []

        def fail_on_third(a, b):
            if 'T_GFP' in Path(a).name and Path(a).suffix != '.part':
                calls.append(a)
                if len(calls) == 3:
                    raise OSError('killed')
            return real(a, b)
        with mock.patch.object(npf.os, 'replace', fail_on_third), self.assertRaises(OSError):
            self.run_fix('--apply')
        self.run_fix('--apply')
        self.assertEqual(len(pd.read_csv(self.raw / 'T_GFP_result.csv')), 2)
        self.assertEqual(len(pd.read_csv(self.res / npf.ARCHIVE / '1_2d_raw/T_GFP_result.csv')), 3)

    def test_stops_on_wrong_image_or_candidates(self):
        (self.images / 'r/T/s1.tif').unlink()
        cv2.imwrite(str(self.images / 'r/T/s1.tif'), self.image[::-1])
        self.write(mean_shift=5.0)
        with self.assertRaisesRegex(Exception, 'not reproduced'):
            self.run_fix('--apply')
        lines = (self.raw / 'T_GFP_result.csv').read_text().splitlines()
        (self.raw / 'T_GFP_result.csv').write_text('\n'.join(lines[:-1]) + '\n')
        with self.assertRaisesRegex(Exception, 'does not give the saved boxes'):
            self.run_fix()
        self.assertTrue((self.res / '3_2d_aligned').is_dir())

    def test_equal_scores_keep_the_saved_choice(self):
        for kept in (0, 1):
            cand = pd.DataFrame({'z': '1', 'class': 'glia', 'x1': ['0', '1'], 'y1': '0', 'x2': ['30', '31'],
                                 'y2': '30', 'score': '0.5', 'decision': 'suppressed_nms'})
            cand.loc[kept, 'decision'] = 'kept'
            self.assertEqual(npf.nms(cand)[0], [kept])

    def test_apply_needs_frozen_tile_positions(self):
        self.save_config(tile_position_params={'enabled': True})
        with self.assertRaisesRegex(SystemExit, 'tile_position_params'):
            self.run_fix('--apply')


if __name__ == '__main__':
    unittest.main()
