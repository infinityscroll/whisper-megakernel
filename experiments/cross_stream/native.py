"""Compare a trusted fresh build's executable GPU sections to the archived programs.

The compiler records build paths in line information. Compare instruction bytes
separately, and *also* require the full images to match the new build's manifest.
This checks codegen only, not host behavior, launch counts or numerical parity.
"""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from . import synth as s
else:
    import synth as s

HERE = Path(__file__).resolve().parent
SYMBOL = '_ZN3wmk17wmk_decoder_rangeILi1280ELi64EEEvNS_4ArgsEii'


def sections(data):
    """Only a single uncompressed SM120 ELF from cuobjdump, never host .text."""
    s.require(len(data) >= 64 and data[:6] == b'\x7fELF\x02\x01'
              and struct.unpack_from('<H', data, 18)[0] == 190, 'not a CUDA ELF')
    off, flags = struct.unpack_from('<QI', data, 40)
    size, count, names = struct.unpack_from('<HHH', data, 58)
    s.require((flags >> 8) & 255 == 120 and size == 64 and 0 < names < count
              and off + count*size <= len(data), 'unexpected SM or section table')

    def header(index):
        return struct.unpack_from('<IIQQQQ', data, off + index*size)

    _, kind, _, _, pos, length = header(names)
    s.require(kind == 3 and pos + length <= len(data), 'invalid section name table')
    strings = data[pos:pos+length]
    result = {}
    for i in range(count):
        n, kind, attrs, _, start, length = header(i)
        if not attrs & 4:  # SHF_EXECINSTR
            continue
        name = strings[n:strings.index(b'\0', n)].decode('ascii')
        s.require(kind == 1 and name.startswith('.text.') and name[6:] not in result
                  and length and length % 16 == 0 and start + length <= len(data), 'bad CUDA text')
        result[name[6:]] = dict(words=length//16, sha256=s.digest(data[start:start+length]))
    s.require(SYMBOL in result, 'missing large-v3 decoder')
    return result


def check_listing(listing, section, count):
    # The historical regex accepts P0..P7 predicates, not the permanently
    # disabled @!PT LDS RZ, [RZ] scheduling slots. Account for every word.
    body, = [p for p in listing.split('Function : ') if p.split('\n', 1)[0].strip() == SYMBOL]
    text = bytearray()
    inactive = 0
    pattern = (r'/\*([0-9a-f]+)\*/\s+([^\n]+?)\s*/\* 0x([0-9a-f]{16}) \*/'
               r'\s*/\* 0x([0-9a-f]{16}) \*/')
    for pc, instruction, lo, hi in re.findall(pattern, body):
        s.require(int(pc, 16) == len(text), 'missing or repeated instruction')
        text.extend(struct.pack('<QQ', int(lo, 16), int(hi, 16)))
        if instruction.startswith('@!PT'):
            s.require(''.join(instruction.split()) == '@!PTLDSRZ,[RZ];', 'unknown inactive slot')
            inactive += 1
    s.require(s.digest(text) == section['sha256'] and section['words'] == count + inactive,
              'disassembly, instruction count or section mismatch')
    return inactive


def check(root):
    reference = json.loads((HERE/'codegen.json').read_bytes())
    expected = json.loads((HERE/'programs.json').read_bytes())
    names = ['base', 'packed', 'async4', 'async6', 'pipe4', 'pipe6']
    current = json.loads(s.binaries(root, names)['manifest_json'])
    s.require(all(current[k] == reference[k] for k in ('ordered', 'nvcc', 'base'))
              and set(current['arms']) == set(names) == set(expected), 'different build or arms')
    for name in names:
        row, old = current['arms'][name], reference['arms'][name]
        s.require(all(row[k] == old[k] for k in ('source', 'usage', 'opcodes', 'spill_free', 'instructions')),
                  'codegen drift: '+name)
        folder = root/name
        image = (folder/'link.1.sm_120.cubin').read_bytes()
        s.require(s.digest(image) == row['cubin_sha256'], 'link image changed: '+name)
        with TemporaryDirectory() as d:
            subprocess.run(['cuobjdump', '-xelf', 'all', folder/s.SO], cwd=d, check=True,
                           stdout=subprocess.DEVNULL)
            images = list(Path(d).glob('*.cubin'))
            s.require(len(images) == 1 and images[0].read_bytes() == image, 'wrong embedded image: '+name)
        table = sections(image)
        s.require(table == expected[name], 'different GPU instructions: '+name)
        listing = subprocess.check_output(['cuobjdump', '-sass', folder/s.SO], text=True)
        inactive = check_listing(listing, table[SYMBOL], row['instructions'])
        print(name, 'matched', len(table), 'executable sections;', inactive, 'disabled slots;',
              'historical image' if row['cubin_sha256'] == old['cubin_sha256'] else 'new image')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, required=True)
    check(p.parse_args().build.resolve())
