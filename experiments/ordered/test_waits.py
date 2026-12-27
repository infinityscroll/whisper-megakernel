"""Run with the checkout root as sole argument."""

from pathlib import Path
import sys, unittest, copy, io, contextlib
import waits

ROOT = Path(sys.argv.pop(1))


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ladder, cls.counter, cls.data = waits.audit(ROOT)

    def test_warp_assignment(self):
        # independent grid-stride enumerator, including tiny and uneven tails
        for grid in (1, 3, 7):
            for width in (1, 2, 8):
                for n in range(2 * grid * width + 2):
                    ref = [
                        sum(len(range(i * width + j, n, grid * width)) for j in range(width))
                        for i in range(grid)
                    ]
                    self.assertEqual(waits.jobs(n, width, grid), ref)

    def test_corruption(self):
        rows = self.ladder["cycles"]
        for damaged in (rows[1:], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                waits.clock_records(damaged)
        damaged = copy.deepcopy(rows)
        damaged[0]["cycles"]["self_score"] = 0
        with self.assertRaises(ValueError):
            waits.clock_records(damaged)

    def test_real_profiles(self):
        for r, w, rows in self.data:
            self.assertEqual(len(rows), 10)
            self.assertEqual(sum(w["self_score_keys"]), 20 * (r["p"] + 1))
            self.assertEqual(sum(w["mlp_up_rows"]), 5120)
            self.assertEqual(sum(w["vocabulary_rows"]), 51866)
            self.assertEqual(sum(w["cross_score_tiles"]), 20 * 188)
        self.assertEqual(
            [sum(row["forced"] for row in rows) for _, _, rows in self.data], [0, 5, 10, 10]
        )

    def test_table(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            waits.render(ROOT)
        self.assertIn("|self_score|252.44|267.84|286.23|436.17|", out.getvalue())
        self.assertIn("|32|N|59.69|38.66|", out.getvalue())
        self.assertEqual(out.getvalue(), Path(__file__).with_name("EVIDENCE.md").read_text())

    def test_private_embed_dependency(self):
        # Abstract read/write test only. Every QKV producer has all its own input;
        # hidden is single-writer and first consumed AFTER all arrive at QKV sync.
        plan = self.ladder["builds"]["ordered"]["attributes"]
        grid, t = plan["grid"], plan["threads"]
        w = waits.W
        consumers = waits.jobs(3 * w, t // 32, grid)
        hidden = set()
        for block in reversed(range(grid)):
            if consumers[block]:
                local = {i for thread in range(t) for i in range(thread, w, t)}
                self.assertEqual(local, set(range(w)))
            for thread in range(t):
                for i in range(block * t + thread, w, t * grid):
                    self.assertNotIn(i, hidden)
                    hidden.add(i)
        self.assertEqual(hidden, set(range(w)))


if __name__ == "__main__":
    unittest.main()
