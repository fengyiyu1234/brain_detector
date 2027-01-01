import unittest

import numpy as np

from src.core.patch_cut_nms import GLIA, cut_sides, drop_cut_boxes, match_cut_boxes
from src.core.stitcher import stitchDetection

TILE = (2048, 2048)
PATCH = (512, 512)
STEP = 384


def det(x1, y1, x2, y2, score, label, px, py):
    return [x1, y1, x2, y2, score, label, px, py]


class CutSidesTest(unittest.TestCase):
    def test_inner_edges_only(self):
        boxes = [[490, 100, 512, 120],      # right edge of patch (0, 0) at 512: cut
                 [0, 100, 20, 120],         # tile border at x 0: not cut
                 [384, 100, 400, 120],      # left edge of patch (384, 0): cut
                 [2030, 100, 2048, 120],    # tile border at 2048 (patch 1536): not cut
                 [200, 200, 230, 230]]      # inside: full
        patches = [[0, 0], [0, 0], [384, 0], [1536, 0], [0, 0]]
        sides = cut_sides(boxes, patches, TILE, PATCH, STEP)
        self.assertEqual(sides.any(axis=1).tolist(), [True, False, True, False, False])
        self.assertTrue(sides[0, 2] and sides[2, 0])


class MatchTest(unittest.TestCase):
    def test_half_box_matches_full_box_of_next_patch(self):
        # cell spans x 490-530; patch (0, 0) ends at 512 and sees x 490-512
        rows = np.array([det(490, 100, 512, 122, 0.9, 0, 0, 0),
                         det(489, 100, 531, 123, 0.6, 0, 384, 0)])
        kept, winner, cover = drop_cut_boxes(rows, TILE, PATCH, STEP)
        self.assertEqual(winner.tolist(), [1, -1])
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(kept[0, 0], 489)
        self.assertGreater(cover[0], 0.9)

    def test_without_rule_nms_keeps_the_half_box(self):
        # the reason for the rule: by score alone the half box wins
        rows = np.array([det(490, 100, 512, 122, 0.9, 0, 0, 0),
                         det(486, 100, 528, 123, 0.6, 0, 384, 0)])
        boxes, picked, _ = stitchDetection(rows[:, :5], return_trace=True)
        self.assertEqual(picked, [0])
        kept, _, _ = drop_cut_boxes(rows, TILE, PATCH, STEP)
        boxes, picked, _ = stitchDetection(kept[:, :5], return_trace=True)
        self.assertAlmostEqual(boxes[0][0], 486)

    def test_small_neighbour_inside_large_glia_box_is_kept(self):
        # a small cut box in the corner of a big glia box: its top / bottom are far from
        # the glia box's, so it is another cell
        rows = np.array([det(495, 150, 512, 168, 0.5, 0, 0, 0),
                         det(430, 100, 560, 230, 0.7, GLIA, 384, 0)])
        winner, _ = match_cut_boxes(rows[:, :4], cut_sides(rows[:, :4], rows[:, 6:8], TILE, PATCH, STEP))
        self.assertEqual(winner.tolist(), [-1, -1])

    def test_full_box_must_cross_the_cut_line(self):
        # the other box ends at the same x: nothing beyond the edge, not the same cell's rest
        rows = np.array([det(490, 100, 512, 122, 0.9, 0, 0, 0),
                         det(470, 100, 511, 122, 0.6, 0, 384, 0)])
        _, winner, _ = drop_cut_boxes(rows, TILE, PATCH, STEP)
        self.assertEqual(winner.tolist(), [-1, -1])

    def test_no_full_box_keeps_the_cut_box(self):
        rows = np.array([det(490, 100, 512, 122, 0.9, 0, 0, 0),
                         det(384, 100, 420, 122, 0.6, 0, 384, 0)])   # also cut (left edge)
        kept, winner, _ = drop_cut_boxes(rows, TILE, PATCH, STEP)
        self.assertEqual(winner.tolist(), [-1, -1])
        self.assertEqual(len(kept), 2)

    def test_glia_priority(self):
        rows = np.array([det(490, 100, 512, 130, 0.9, GLIA, 0, 0),
                         det(489, 101, 540, 131, 0.6, 0, 384, 0)])
        kept, winner, _ = drop_cut_boxes(rows, TILE, PATCH, STEP)
        self.assertEqual(winner.tolist(), [1, -1])
        self.assertEqual(kept[0, 5], GLIA)
        # a neuron cut box does not make a glia full box neuron
        rows[:, 5] = [0, GLIA]
        kept, _, _ = drop_cut_boxes(rows, TILE, PATCH, STEP)
        self.assertEqual(kept[0, 5], GLIA)

    def test_corner_cut_and_best_alignment(self):
        # cut on right and bottom (corner of patch 0,0); two full boxes, the closer wins
        rows = np.array([det(495, 495, 512, 512, 0.8, 0, 0, 0),
                         det(494, 494, 520, 522, 0.5, 0, 384, 384),
                         det(490, 492, 521, 524, 0.5, 0, 384, 384)])
        _, winner, _ = drop_cut_boxes(rows, TILE, PATCH, STEP)
        self.assertEqual(winner.tolist(), [1, -1, -1])


if __name__ == "__main__":
    unittest.main()
