import unittest
from live_demo import byte_range


class AudioRangeTests(unittest.TestCase):
    def test_browser_seeking_and_suffix_ranges(self):
        self.assertEqual(byte_range(None, 100), (0, 99, False))
        self.assertEqual(byte_range("bytes=20-39", 100), (20, 39, True))
        self.assertEqual(byte_range("bytes=90-500", 100), (90, 99, True))
        self.assertEqual(byte_range("bytes=20-", 100), (20, 99, True))
        self.assertEqual(byte_range("bytes=-10", 100), (90, 99, True))

    def test_invalid_or_multirange_requests_rejected(self):
        for value in ("bytes=100-", "bytes=20-10", "bytes=0-1,5-6", "bytes=-0", "bytes=-", "bad"):
            with self.assertRaises(ValueError): byte_range(value, 100)


if __name__ == "__main__": unittest.main()
