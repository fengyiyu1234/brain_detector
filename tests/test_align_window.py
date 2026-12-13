"""Stage 2.5 nonblank_center sampling window and its compatibility with older settings."""
import os
import tempfile
import unittest
from pathlib import Path

from src.core.align_window import (nonblank_center_window, nonblank_indices, resolve_window_mode,
                                   tile_windows)
from src.core.point_cloud_aligner import resolve_align_settings

ROUTING = [{'id': 'GFP', 'type': 'soma'}, {'id': 'RFP', 'type': 'soma'}]


def _tile(root, channel, tile, sizes):
    folder = Path(root) / channel / tile.split('_')[0] / tile
    folder.mkdir(parents=True, exist_ok=True)
    for i, size in enumerate(sizes, 1):
        (folder / f'{tile}_{i:04d}.tif').write_bytes(b'\0' * size)
    return folder


class WindowTests(unittest.TestCase):
    def test_centre_and_clamp(self):
        self.assertEqual(nonblank_center_window(list(range(101, 701)), 100), (350, 450, 100))
        self.assertEqual(nonblank_center_window(list(range(1, 41)), 100), (1, 41, 40))
        self.assertIsNone(nonblank_center_window([], 100))

    def test_fewer_than_count_uses_all_even_with_gaps(self):
        self.assertEqual(nonblank_center_window([5, 6, 200], 10), (5, 201, 3))

    def test_window_stays_inside_nonblank_range(self):
        start, stop, n = nonblank_center_window(list(range(1, 60)) + list(range(400, 420)), 50)
        self.assertGreaterEqual(start, 1)
        self.assertLessEqual(stop, 420)
        self.assertEqual(stop - start, 50)

    def test_blank_slices_at_both_ends_and_all_channels_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            sizes = [10] * 3 + [100] * 6 + [10] * 3
            gfp = _tile(tmp, 'g', '100_200', sizes)
            rfp_sizes = list(sizes)
            rfp_sizes[4] = 10                      # one channel blank -> slice blank
            _tile(tmp, 'r', '100_200', rfp_sizes)
            idx, n = nonblank_indices(str(gfp), [f'{tmp}/g', f'{tmp}/r'], f'{tmp}/g', 50)
            self.assertEqual(n, 12)
            self.assertEqual(idx, [4, 6, 7, 8, 9])
            w = tile_windows([str(gfp)], f'{tmp}/g', [f'{tmp}/g', f'{tmp}/r'], 5, 50)['100_200']
            self.assertEqual((w['start'], w['stop']), (4, 10))   # <= count non-blank: all used
            w = tile_windows([str(gfp)], f'{tmp}/g', [f'{tmp}/g', f'{tmp}/r'], 3, 50)['100_200']
            self.assertEqual((w['start'], w['stop'], w['n_nonblank_in_window']), (6, 9, 3))

    def test_all_blank_and_mismatched_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            gfp = _tile(tmp, 'g', '100_200', [10] * 5)
            _tile(tmp, 'r', '100_200', [10] * 5)
            w = tile_windows([str(gfp)], f'{tmp}/g', [f'{tmp}/g', f'{tmp}/r'], 4, 50)['100_200']
            self.assertIsNone(w['start'])
            _tile(tmp, 'o', '100_200', [10] * 4)
            with self.assertRaisesRegex(ValueError, 'slices'):
                nonblank_indices(str(gfp), [f'{tmp}/o'], f'{tmp}/g', 50)


class NonblankRangeTests(unittest.TestCase):


    def test_tile_windows_record_nonblank_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            gfp = _tile(tmp, 'g', '100_200', [10] * 3 + [100] * 6 + [10] * 3)
            w = tile_windows([str(gfp)], f'{tmp}/g', [f'{tmp}/g'], 3, 50)['100_200']
            self.assertEqual((w['first_nonblank'], w['last_nonblank']), (4, 9))


class SettingsTests(unittest.TestCase):
    def test_old_configs_unchanged(self):
        for pa in ({'sample_z_start_slice': 501, 'sample_z_count': 100}, {'sample_z_center_count': 100}, {}):
            config = {'pre_align_params': pa}
            base = resolve_align_settings(config, ROUTING)
            self.assertEqual(resolve_window_mode(config, dict(base)), base)

    def test_mode_adds_keys_and_excludes_fixed_start(self):
        config = {'pre_align_params': {'sample_z_mode': 'nonblank_center', 'sample_z_count': 100}}
        s = resolve_window_mode(config, resolve_align_settings(config, ROUTING))
        self.assertEqual((s['sample_z_mode'], s['blank_image_max_bytes'], s['sample_z_count']),
                         ('nonblank_center', 1_000_000, 100))
        bad = {'pre_align_params': {'sample_z_mode': 'nonblank_center', 'sample_z_start_slice': 5,
                                    'sample_z_count': 10}}
        with self.assertRaises(ValueError):
            resolve_window_mode(bad, resolve_align_settings(bad, ROUTING))
        dense = {'pre_align_params': {'sample_z_mode': 'soma_dense', 'sample_z_count': 100}}
        self.assertEqual(resolve_window_mode(dense, resolve_align_settings(dense, ROUTING))
                         ['sample_z_mode'], 'soma_dense')
        unknown = {'pre_align_params': {'sample_z_mode': 'densest', 'sample_z_count': 100}}
        with self.assertRaises(ValueError):
            resolve_window_mode(unknown, resolve_align_settings(unknown, ROUTING))


if __name__ == '__main__':
    unittest.main()
