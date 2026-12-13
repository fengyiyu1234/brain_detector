"""Validation of the sample_z_* settings."""
import unittest
from src.core.point_cloud_aligner import resolve_align_settings


class AlignmentSampleWindowTests(unittest.TestCase):


    def test_invalid_explicit_parameters(self):
        bad = [
            {'sample_z_start_slice': value, 'sample_z_count': 100}
            for value in (True, 0, -1, 1.5)
        ] + [
            {'sample_z_start_slice': 501, 'sample_z_count': value}
            for value in (True, 0, -1, 1.5)
        ] + [
            {'sample_z_start_slice': 501, 'sample_z_start_fraction': .625},
            {'sample_z_count': 100, 'sample_z_center_count': 50},
        ]
        for params in bad:
            with self.subTest(params=params), self.assertRaises(ValueError):
                resolve_align_settings({'pre_align_params': params},
                                       [{'id': 'GFP', 'type': 'soma'}])

    def test_invalid_fraction_and_count(self):
        for fraction, count in [(True, 100), (-.1, 100), (1, 100),
                                (float('nan'), 100), (.625, 0), (.625, True)]:
            with self.subTest(fraction=fraction, count=count), self.assertRaises(ValueError):
                resolve_align_settings({'pre_align_params': {
                    'sample_z_start_fraction': fraction, 'sample_z_center_count': count}},
                    [{'id': 'GFP', 'type': 'soma'}])


if __name__ == '__main__':
    unittest.main()
