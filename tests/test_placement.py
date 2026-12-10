"""Regression checks for the offline-SMT failure on Polus c4."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rank import placement


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.cores = [list(range(c * 8, c * 8 + 8)) for c in range(20)]

    def test_full_node_layouts_are_disjoint(self):
        for ranks, threads in [(1, 1), (1, 20), (1, 160), (20, 1), (20, 8), (2, 1)]:
            masks = [set(placement(self.cores, ranks, threads, r)) for r in range(ranks)]
            self.assertEqual(len(set.union(*masks)), ranks * threads)

    def test_smt2_rejects_smt8_requests(self):
        for ranks, threads in [(1, 160), (20, 8)]:
            with self.assertRaisesRegex(RuntimeError, 'online/allowed SMT'):
                placement([c[:2] for c in self.cores], ranks, threads, 0)

    def test_hybrid_rank_stays_on_one_core(self):
        for rank in range(20):
            self.assertEqual(placement(self.cores, 20, 8, rank), self.cores[rank])

    def test_mpi_uses_different_physical_cores(self):
        self.assertEqual([placement(self.cores, 20, 1, r) for r in range(20)],
                         [[c[0]] for c in self.cores])


if __name__ == '__main__':
    unittest.main()
