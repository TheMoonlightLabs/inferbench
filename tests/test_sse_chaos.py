import unittest
from sse_chaos import run_sse_edge_cases


class TestSSEChaos(unittest.TestCase):
    def test_sse_edge_cases(self):
        results = run_sse_edge_cases()
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertTrue(r.passed, f"{r.case_name} failed: {r.detail}")


if __name__ == "__main__":
    unittest.main()
