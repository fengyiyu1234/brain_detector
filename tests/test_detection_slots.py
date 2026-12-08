"""Detection process slots: several tile processes may share one GPU."""
import unittest

from scripts.run_inference import detection_slots


class DetectionSlotsTests(unittest.TestCase):
    def test_one_process_per_gpu_by_default(self):
        self.assertEqual(detection_slots(4, 1), [0, 1, 2, 3])

    def test_processes_interleave_across_gpus(self):
        # The first two processes start on different GPUs.
        self.assertEqual(detection_slots(2, 2), [0, 1, 0, 1])
        self.assertEqual(detection_slots(1, 3), [0, 0, 0])

    def test_no_gpu_runs_one_cpu_process(self):
        self.assertEqual(detection_slots(0, 2), [None])

    def test_invalid_count_is_rejected(self):
        for value in (0, -1, 1.5, '2', True, None):
            with self.assertRaises(ValueError):
                detection_slots(2, value)


if __name__ == '__main__':
    unittest.main()
