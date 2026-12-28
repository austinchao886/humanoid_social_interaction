import unittest

from motion_models.scripts.ardy_online import windows


class OnlineTest(unittest.TestCase):
    def test_reads_only_current_sample_and_clips_tail(self):
        reads = []

        def observe(frame):
            reads.append(frame)
            return 1, 1 if frame == 0 else -1

        stream = windows(10, 4, 4, 8, observe)
        self.assertEqual(next(stream), (0, 4, 45))
        self.assertEqual(reads, [0])
        self.assertEqual(list(stream), [(4, 4, -45), (8, 2, -45)])
        self.assertEqual(reads, [0, 4, 8])

    def test_invalid_stride(self):
        for stride in (0, -4, 2, 12, 4.0):
            with self.subTest(stride=stride), self.assertRaises(ValueError):
                next(windows(20, stride, 4, 8, lambda frame: (1, 0)))
