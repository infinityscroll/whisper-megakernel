"""A symbolic, adversarial cp.async queue and staging check. No device inference."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import build, stream_patch
else:
    import build
    import stream_patch


def queue(depth, *, late=False, lost_drain=False, premature=False, alias=False):
    """Newest commits may not be visible. Model a reader per thread, not per warp."""
    if depth not in (4, 6):
        raise ValueError("depth")
    live = {}
    copied = []
    for thread in range(256):
        cells = [d * 256 + (thread if not alias else thread % 32) for d in range(depth)]
        if any(slot in live for slot in cells):
            raise ValueError("two owners")
        pending = []

        def issue(index):
            ptr = cells[index % depth]
            if ptr in live:
                raise ValueError("refill before read")
            live[ptr] = None
            pending.append((ptr, index))

        for k in range(depth):
            issue(k)
        for k in range(23):
            # Finish only the *minimum* prefix promised by wait_group.
            keep = depth - 1 + int(late) if k < 23 - depth or lost_drain else 0
            while len(pending) > keep:
                slot, source = pending.pop(0)
                live[slot] = source
            if premature and k + depth < 23:
                issue(k + depth)
            slot = cells[k % depth]
            if live[slot] != k:
                raise ValueError("read before ready")
            copied.append((thread, live.pop(slot)))
            if k + depth < 23:
                issue(k + depth)
        if pending:
            raise ValueError("unfinished groups")
        for slot in cells:
            live[slot] = "owned"
    return copied


class StreamContract(unittest.TestCase):
    def test_slowest_permitted_producer(self):
        expected = [(tid, c) for tid in range(256) for c in range(23)]
        for depth in (4, 6):
            self.assertEqual(queue(depth), expected)
            for flaw in ("late", "lost_drain", "premature", "alias"):
                with self.subTest(flaw=flaw), self.assertRaises(ValueError):
                    queue(depth, **{flaw: True})

    def test_cross_offsets(self):
        # runtime.pack_values maps each natural row to one component of uint4.
        # Verify 1,920,000 unique addresses and the exact order of each column.
        seen = bytearray(1500 * 1280)
        for tid in range(256):
            group, lane = divmod(tid, 32)
            for col in range(lane, 1280, 32):
                order = []
                for chunk in range(23):
                    base = ((chunk * 8 + group) * 1280 + col) * 8
                    for component in range(8):
                        physical = base + component
                        seen[physical] += 1
                        row = (
                            (physical // (64 * 1280)) * 64
                            + (physical % 8) * 8
                            + ((physical // (8 * 1280)) % 8)
                        )
                        if physical // 8 % 1280 != col:
                            self.fail("wrong column")
                        order.append(row)
                for row in range(1472 + group, 1500, 8):
                    seen[row * 1280 + col] += 1
                    order.append(row)
                self.assertEqual(order, list(range(group, 1500, 8)))
        self.assertEqual(seen, b"\x01" * len(seen))

    def test_exact_overlays(self):
        with TemporaryDirectory() as root:
            for name, (packed, depth, phase) in build.ARMS.items():
                folder = Path(root) / name
                flags = build.prepare(name, folder)
                text = (folder / "csrc/decoder.cu").read_text()
                label = (folder / "csrc/bindings.cpp").read_text()
                self.assertEqual("trial_cross_stream" in label, name != "base")
                self.assertEqual("-DWMK_PACK_CROSS_PROBS=1" in flags, packed)
                if name == "base":
                    self.assertEqual(
                        {k: build.digest(folder / "csrc" / k) for k in build.ORIGINAL},
                        build.ORIGINAL,
                    )
                if depth:
                    self.assertEqual(text.count(f"#define WMK_V_STAGES {depth}"), 1)
                    self.assertLess(
                        text.index("stream_v::issue("),
                        text.index("if constexpr (local_probs)", text.index(stream_patch.INIT)),
                    )
                    self.assertLess(text.index("stream_v::retire("), text.index("1472 + group;"))
                    self.assertIn("slot*kThreads+threadIdx.x", text)
                    with self.assertRaises(ValueError):
                        stream_patch.apply(text, packed, depth, phase)
                else:
                    self.assertNotIn("cp.async.", text)

    def test_stale_source_and_wrong_parent(self):
        base = (build.REPO / "csrc/decoder.cu").read_text()
        for mutated in (base + stream_patch.TAKE, base.replace(stream_patch.INIT, "")):
            with self.assertRaises(ValueError):
                stream_patch.apply(mutated, False, 4, 1)
        for bad in [(False, 3, 1), (False, 6, 2), (False, 4.0, 1), (True, 4, 1)]:
            with self.assertRaises(ValueError):
                stream_patch.apply(base, *bad)

    def test_generated_source_receipts(self):
        frozen = Path(__file__).with_name("codegen.json")
        receipt = json.loads(frozen.read_text())
        self.assertEqual((receipt["base"], receipt["ordered"]), (build.ORIGINAL, build.ORDERED))
        self.assertEqual(set(build.ARMS), set(receipt["arms"]))
        with TemporaryDirectory() as root:
            for name, record in receipt["arms"].items():
                work = Path(root) / name
                build.prepare(name, work)
                self.assertEqual(
                    record["source"],
                    {path: build.digest(work / "csrc" / path) for path in build.ORIGINAL},
                )
                self.assertTrue(record["spill_free"])
                ops = record["opcodes"]
                depth = build.ARMS[name][1]
                self.assertEqual(ops["MEMBAR.ALL.GPU"], 11)
                self.assertEqual(ops.get("LDGSTS.E.BYPASS.128", 0), depth + 1 if depth else 0)
                self.assertEqual(ops.get("LDGDEPBAR", 0), ops.get("LDGSTS.E.BYPASS.128", 0))


if __name__ == "__main__":
    unittest.main()
