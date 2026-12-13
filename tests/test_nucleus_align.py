"""nucleus_first alignment (src/core/nucleus_align.py) and nucleus-unit matching
(stitcher.unify_nucleus_matches) on synthetic data."""
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.core import nucleus_align as na
from src.core.stitcher import unify_nucleus_matches


def _vol(x, y, z0, z1, half=6.0):
    return {'x1_3d': x - half, 'x2_3d': x + half, 'y1_3d': y - half, 'y2_3d': y + half,
            'z_min': z0, 'z_max': z1}


def _settings(**extra):
    settings = {'stitching_reference_channel': 'Olig2', 'tf_ch_ids': ['Sox9', 'Olig2'],
                'soma_ch_ids': ['RFP', 'GFP'], 'reference_channel': 'RFP', 'tf_align_mode': 'sequential_joint'}
    config = {'pre_align_params': {'nucleus_first': {'min_pairs_soma': 40, **extra}}}
    return na.resolve_nucleus_first(config, settings)


class NucleusFirstProfile(unittest.TestCase):
    def test_tilted_tile_is_recovered(self):
        """Sox9 raw = Olig2 - (tilt(z), dz): the estimated profile undoes it."""
        rng = np.random.default_rng(1)
        n, depth = 30000, 400
        xy = rng.uniform(0, 2000, (n, 2))
        z = rng.integers(1, depth, n)

        def tilt(zz):
            return 8.0 - 16.0 * zz / depth, 3.0 + 0.0 * zz

        olig2 = [_vol(x, y, zz, zz) for (x, y), zz in zip(xy, z)]
        tx, ty = tilt(z)
        sox9 = [_vol(x - a, y - b, zz - 2, zz - 2) for (x, y), zz, a, b in zip(xy, z, tx, ty)]
        soma_idx = rng.choice(n, 3000, replace=False)
        rfp = [_vol(xy[i, 0] - 2.0, xy[i, 1] + 1.0, z[i] - 2, z[i] + 2, half=14) for i in soma_idx]
        gfp = [_vol(xy[i, 0] - 2.0 + 4.0, xy[i, 1] + 1.0, z[i] - 3, z[i] + 1, half=14) for i in soma_idx]
        profiles, report = na.tile_profiles({'Olig2': olig2, 'Sox9': sox9, 'RFP': rfp, 'GFP': gfp}, _settings())

        self.assertEqual(profiles['Olig2'], ([], 0))
        knots, dz = profiles['Sox9']
        self.assertEqual(dz, 2)
        probe = np.array([60.0, 200.0, 340.0])
        sx, sy = na.evaluate(knots, probe - 2)        # profile is keyed on Sox9's own raw depth
        wx, wy = tilt(probe)
        np.testing.assert_allclose(sx, wx, atol=1.5)
        np.testing.assert_allclose(sy, wy, atol=1.5)
        # RFP sits 2 px left / 1 px down of its nucleus and no z shift
        rx, ry = na.evaluate(profiles['RFP'][0], [200.0])
        self.assertAlmostEqual(float(rx[0]), 2.0, delta=1.5)
        self.assertAlmostEqual(float(ry[0]), -1.0, delta=1.5)
        self.assertEqual(profiles['RFP'][1], 0)
        # GFP is RFP moved +4 px in x and -1 layer
        gx, _ = na.evaluate(profiles['GFP'][0], [200.0])
        self.assertAlmostEqual(float(gx[0]), -2.0, delta=1.5)
        self.assertEqual(profiles['GFP'][1], 1)

    def test_unknown_key_rejected(self):
        with self.assertRaises(ValueError):
            na.resolve_nucleus_first({'pre_align_params': {'nucleus_first': {'bogus': 1}}},
                                     {'tf_ch_ids': ['Sox9'], 'soma_ch_ids': ['RFP']})

    def test_off_by_default(self):
        settings = {'tf_ch_ids': ['Sox9'], 'soma_ch_ids': ['RFP']}
        self.assertNotIn('nucleus_first', na.resolve_nucleus_first({}, dict(settings)))

    def test_apply_profile(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, 'in.csv'), os.path.join(d, 'out.csv')
            pd.DataFrame({'slice_name': ['s1', 's2', 's3'], 'x1': [0.0, 0, 0], 'y1': [0.0, 0, 0],
                          'x2': [10.0, 10, 10], 'y2': [10.0, 10, 10], 'class': ['a'] * 3,
                          'score': [1.0] * 3, 'mean': [1.0] * 3, 'z': [1, 2, 3]}).to_csv(src, index=False)
            na.apply_profile_to_csv(src, [[1, 0.0, 0.0], [3, 4.0, -2.0]], 1, out, ['s1', 's2', 's3'], 't', 'Sox9')
            df = pd.read_csv(out, keep_default_na=False)
            self.assertEqual(df['x1'].tolist(), [0.0, 2.0, 4.0])
            self.assertEqual(df['y2'].tolist(), [10.0, 9.0, 8.0])
            self.assertEqual(df['z'].tolist(), [2, 3, 4])
            self.assertEqual(df['slice_name'].tolist(), ['s2', 's3', ''])


class NucleusUnitMatching(unittest.TestCase):
    def _soma(self, cls):
        return {'class': cls, 'source_tracks': [('RFP', {'track_id': 's'})], 'match_evidence': []}

    def _attach(self, soma, channel, track, ratio):
        soma['source_tracks'].append((channel, track))
        soma['match_evidence'].append({'match_type': 'tf_containment', 'channel': channel,
                                       'track_id': track['track_id'], 'center_distance_ratio': ratio})
        soma['class'] = soma['class'] + '_' + channel

    def test_split_nucleus_joins_the_closer_soma(self):
        sox, olig = {'track_id': 'sx'}, {'track_id': 'ol'}
        a, b = self._soma('glia_RFP'), self._soma('neuron_RFP')
        self._attach(a, 'Sox9', sox, 0.1)
        self._attach(b, 'Olig2', olig, 0.3)
        moved = unify_nucleus_matches([a, b], [[('Sox9', 0), ('Olig2', 0)]],
                                      {'Sox9': [sox], 'Olig2': [olig]}, ['Sox9', 'Olig2'])
        self.assertEqual(moved, 1)
        self.assertEqual(a['class'], 'glia_Olig2_RFP_Sox9')
        self.assertEqual(b['class'], 'neuron_RFP')
        self.assertFalse(any(e.get('track_id') == 'ol' for e in b['match_evidence']))

    def test_unplaced_half_follows(self):
        sox, olig = {'track_id': 'sx'}, {'track_id': 'ol'}
        a = self._soma('glia_RFP')
        self._attach(a, 'Sox9', sox, 0.2)
        unify_nucleus_matches([a], [[('Sox9', 0), ('Olig2', 0)]], {'Sox9': [sox], 'Olig2': [olig]},
                              ['Sox9', 'Olig2'])
        self.assertEqual(a['class'], 'glia_Olig2_RFP_Sox9')

    def test_unplaced_nucleus_stays_unmatched(self):
        a = self._soma('glia_RFP')
        moved = unify_nucleus_matches([a], [[('Sox9', 0), ('Olig2', 0)]],
                                      {'Sox9': [{'track_id': 'x'}], 'Olig2': [{'track_id': 'y'}]},
                                      ['Sox9', 'Olig2'])
        self.assertEqual((moved, a['class']), (0, 'glia_RFP'))

    def test_unit_evidence_is_written(self):
        # Stage 4 writes every match_evidence entry to coloc_match_evidence.csv.
        from src.core.coloc_sources import write_match_evidence
        sox, olig = {'track_id': 'sx'}, {'track_id': 'ol'}
        a = self._soma('glia_RFP')
        a['coloc_id'] = 'coloc:a'
        self._attach(a, 'Sox9', sox, 0.2)
        unify_nucleus_matches([a], [[('Sox9', 0), ('Olig2', 0)]], {'Sox9': [sox], 'Olig2': [olig]},
                              ['Sox9', 'Olig2'])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'coloc_match_evidence.csv')
            write_match_evidence(path, [a])
            rows = pd.read_csv(path)
        unit = rows[rows.match_type == 'tf_nucleus_unit']
        self.assertEqual(unit[['channel', 'reason']].values.tolist(), [['Olig2', 'added_with_nucleus']])


class AlwaysOnTest(unittest.TestCase):
    def test_pre_align_runs_ignore_the_config(self):
        from scripts.run_inference import always_nucleus_first
        for pre, tf in (({}, {}), ({'nucleus_first': False}, {'nucleus_unit_match': False})):
            config = always_nucleus_first({'pipeline_mode': 'pre_align', 'pre_align_params': pre,
                                           'z_linker': {'tf': tf}})
            self.assertIs(config['pre_align_params']['nucleus_first'], True)
            self.assertIs(config['z_linker']['tf']['nucleus_unit_match'], True)
        self.assertEqual(always_nucleus_first({'pipeline_mode': 'post_align'}),
                         {'pipeline_mode': 'post_align'})


if __name__ == '__main__':
    unittest.main()


class NucleusFirstTiles(unittest.TestCase):
    """align_tile on a tissue tile and a near-empty tile, then fill_unmeasured."""

    def _write_tile(self, root, tile, n, rng, shift=(4.0, -3.0), dz=2, depth=120):
        det = os.path.join(root, 'det')
        tile_dir = os.path.join(root, 'raw', tile)
        os.makedirs(det, exist_ok=True)
        os.makedirs(tile_dir, exist_ok=True)
        for z in range(1, depth + 1):
            open(os.path.join(tile_dir, f'{tile}_{z:05d}.tif'), 'w').close()
        xy = rng.uniform(50, 1950, (n, 2))
        zz = rng.integers(10, depth - 10, n)

        def rows(points, layers, half, cls):
            out = []
            for (x, y), z in zip(points, layers):
                for layer in z:
                    out.append(dict(slice_name=f'{tile}_{layer:05d}', x1=x - half, y1=y - half, x2=x + half,
                                    y2=y + half, **{'class': cls}, score=0.9, mean=100.0, z=int(layer)))
            return pd.DataFrame(out)

        rows(xy, [[z] for z in zz], 6, 'nucleus').to_csv(os.path.join(det, f'{tile}_Olig2_result.csv'), index=False)
        rows(xy - np.array(shift), [[z - dz] for z in zz], 6, 'nucleus').to_csv(
            os.path.join(det, f'{tile}_Sox9_result.csv'), index=False)
        k = max(n // 10, 1)
        rows(xy[:k], [[z - 1, z, z + 1] for z in zz[:k]], 14, 'glia').to_csv(
            os.path.join(det, f'{tile}_RFP_result.csv'), index=False)
        return det, tile_dir

    def test_empty_tile_gets_sample_median(self):
        rng = np.random.default_rng(3)
        routing = [{'id': 'RFP', 'type': 'soma'}, {'id': 'Sox9', 'type': 'tf'}, {'id': 'Olig2', 'type': 'tf'}]
        settings = {'stitching_reference_channel': 'Olig2', 'tf_ch_ids': ['Sox9', 'Olig2'], 'soma_ch_ids': ['RFP'],
                    'reference_channel': 'RFP', 'tf_align_mode': 'chain',
                    'z_link': {'soma': {'iou_thresh': 0.35, 'min_z_layers': 1, 'max_cell_z_span': 5, 'max_z_gap': 0},
                               'tf': {'iou_thresh': 0.25, 'min_z_layers': 1, 'max_cell_z_span': 3, 'max_z_gap': 0}}}
        settings = na.resolve_nucleus_first({'pre_align_params': {'nucleus_first': {'min_pairs_soma': 30}}}, settings)
        with tempfile.TemporaryDirectory() as root:
            det, full = self._write_tile(root, 'A_1', 8000, rng)
            _, sparse = self._write_tile(root, 'B_1', 5, rng)
            align = os.path.join(root, 'align')
            for tile_dir in (full, sparse):
                na.align_tile(tile_dir, det, align, routing, settings)
            with open(os.path.join(align, 'B_1_offsets.json')) as handle:
                self.assertFalse(handle and json.load(handle)['Sox9']['measured'])
            filled = na.fill_unmeasured(['A_1', 'B_1'], det, align, routing, settings)
            self.assertIn('Sox9', filled['B_1'])
            self.assertNotIn('A_1', filled)
            with open(os.path.join(align, 'A_1_offsets.json')) as handle:
                a = json.load(handle)
            with open(os.path.join(align, 'B_1_offsets.json')) as handle:
                b = json.load(handle)
            self.assertEqual((a['Sox9']['dx'], a['Sox9']['dy'], a['Sox9']['dz']), (4, -3, 2))
            self.assertEqual((b['Sox9']['dx'], b['Sox9']['dy'], b['Sox9']['dz']), (4, -3, 2))
            self.assertTrue(b['Sox9']['filled_from_sample_median'])
            moved = pd.read_csv(os.path.join(align, 'B_1_Sox9_result.csv'))
            raw = pd.read_csv(os.path.join(det, 'B_1_Sox9_result.csv'))
            np.testing.assert_allclose(moved['x1'] - raw['x1'], 4.0)
            np.testing.assert_array_equal(moved['z'] - raw['z'], 2)
            # checkpoints still valid after the fill, and a second fill is a no-op
            self.assertTrue(na.tile_done('B_1', det, align, routing, settings))
            self.assertEqual(na.fill_unmeasured(['A_1', 'B_1'], det, align, routing, settings), {})
