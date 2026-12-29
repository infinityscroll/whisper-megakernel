"""Small negative controls. No CUDA tools, Torch or weights required."""
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile
import unittest

from . import native, verify


class Archive(unittest.TestCase):
    def test_corrupt_index_and_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'copy'
            shutil.copytree(verify.RECORD, path)
            verify.inventory(path)
            (path / 'synccheck.txt').write_text('ERROR SUMMARY: 0 errors\n')
            with self.assertRaisesRegex(ValueError, 'different development archive'):
                verify.inventory(path)
            (path / 'INDEX.sha256').write_text('')
            with self.assertRaisesRegex(ValueError, 'different development archive'):
                verify.inventory(path)

    def test_stale_counter_with_new_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'copy'
            shutil.copytree(verify.RECORD, path)
            file = path / 'trace' / 'trace.json'
            record = verify.read(file)
            record['arms']['pipe6']['direct']['kernels'] = 2
            file.write_bytes(verify.synth.encoded(record))
            (file.parent / 'SHA256SUMS').write_bytes(verify.synth.sums({file.name: file.read_bytes()}))
            with self.assertRaisesRegex(ValueError, 'CUPTI result'):
                verify.check_trace(path, verify.read(path/'full'/'run.json'))

    def test_executable_section_and_disabled_word(self):
        with self.assertRaisesRegex(ValueError, 'CUDA ELF'):
            native.sections(b'not a native program')
        listing = ('Function : '+native.SYMBOL+'\n'
                   ' /*0000*/ NOP ; /* 0x0000000000000001 */\n /* 0x0000000000000000 */\n'
                   ' /*0010*/ @!PT LDS RZ, [RZ] ; /* 0x0000000000000002 */\n /* 0x0000000000000000 */')
        raw = b''.join(n.to_bytes(16, 'little') for n in (1, 2))
        expected = dict(sha256=sha256(raw).hexdigest(), words=2)
        self.assertEqual(native.check_listing(listing, expected, 1), 1)
        for old, new in [('0000000000000001', '0000000000000003'), ('0010', '0020'), ('@!PT', '@!P1')]:
            with self.subTest(change=new), self.assertRaises(ValueError):
                native.check_listing(listing.replace(old, new), expected, 1)


if __name__ == '__main__':
    unittest.main()
