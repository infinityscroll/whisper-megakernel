"""Compile named, isolated ordered Whisper trials; do not modify .build/current.

Runs nvcc, not CUDA kernels. The original release source is pinned; every arm
uses the production host binding and device occupancy admission, not a custom
reimplementation. Use a fresh path outside the repository on Linux x86-64.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ORIGINAL = {
    "decoder.cu": "ef47bdd8b83bcaca1940e6ad070ef1d023fa9b2f2459c7814d39d83ed00c71ef",
    "decoder.h": "3d8ef23aebfd66aec7df9ae86f57eae937b265cd79e3f4c65c1271d28c7e9f3b",
    "bindings.cpp": "b3a6558db1517f6010c2791bd3bec97f8f9b683b58cd19f73c359cb36923f8ba",
}
PROBS = HERE.parent / "ordered/packed.patch"
PACK_SHA = "513db75a32f323e94a7a3859bdeebeee1ba6d7b70818ef1066b4954e463b07b4"
# Same flags as scripts/build.sh WMK_PRESET=ordered, including the half2
# permutation (effective 128-bit loads, NOT the reassociated WMK_BITS=128).
ORDERED = dict(
    THREADS=256,
    TILE=32,
    BITS=32,
    LOCAL_NORM=1,
    STRIPES=1,
    CLOCKS=0,
    UNROLL=4,
    V_UNROLL=1,
    KEY_TILE=1,
    NO_ALLOC=0,
    HINT=0,
    GRID_FACTOR=3,
    VALUES8=1,
    KEYS4=0,
    FUSED_PROBS=1,
    DOWN_LOOKAHEAD=0,
    VECTOR_X=0,
    SPLIT_V=0,
    PAIR_DOWN=1,
    NORM_EARLY=1,
    LOCAL_SELF=0,
    BALANCE_UP=0,
)
# (packed probability registers, streaming stages, issue phase)
ARMS = {
    "base": (False, 0, 0),
    "packed": (True, 0, 0),
    "async4": (False, 4, 1),
    "async6": (False, 6, 1),
    "pipe4": (True, 4, 1),
    "pipe6": (True, 6, 1),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def command(args, folder, log):
    with (folder / log).open("xb") as out:
        subprocess.run(args, cwd=folder, stdout=out, stderr=subprocess.STDOUT, check=True)


def prepare(name, folder):
    packed, depth, phase = ARMS[name]
    root = folder / "csrc"
    for f, h in ORIGINAL.items():
        require(digest(REPO / "csrc" / f) == h, "unexpected base " + f)
    root.mkdir(parents=True, exist_ok=False)
    for f in ORIGINAL:
        shutil.copyfile(REPO / "csrc" / f, root / f)
    if packed:
        require(digest(PROBS) == PACK_SHA, "different ordered probability patch")
        subprocess.run(
            ["git", "apply", "--no-index", "--include=csrc/decoder.cu", str(PROBS)],
            check=True,
            cwd=folder,
        )
        require("probabilities<pack>" in (root / "decoder.cu").read_text(), "packed patch skipped")
    if name != "base":
        binding = root / "bindings.cpp"
        anchor = 'return py::dict("name"_a='
        text = binding.read_text()
        require(text.count(anchor) == 1, "binding label anchor")
        binding.write_text(
            text.replace(anchor, 'return py::dict("trial_cross_stream"_a="' + name + '", "name"_a=')
        )
    if depth:
        if __package__:
            from .stream_patch import apply
        else:
            from stream_patch import apply

        cu = root / "decoder.cu"
        cu.write_text(apply(cu.read_text(), packed, depth, phase))
    return [f"-DWMK_{k}={v}" for k, v in ORDERED.items()] + (
        ["-DWMK_PACK_CROSS_PROBS=1"] if packed else []
    )


def compile_device(folder, flags, cuda):
    lib = cuda / ("lib64" if (cuda / "lib64").is_dir() else "lib")
    arch = ["--generate-code=arch=compute_120,code=[sm_120]"]
    command(
        [
            "nvcc",
            *flags,
            "-O3",
            "-DNDEBUG",
            "-std=c++17",
            *arch,
            "-lineinfo",
            "-Xptxas=-v",
            "-Xcompiler=-fPIC,-fvisibility=hidden",
            "-dc",
            "csrc/decoder.cu",
            "-o",
            "device.o",
        ],
        folder,
        "device.log",
    )
    command(
        [
            "nvcc",
            *arch,
            "-Xcompiler=-fPIC",
            "--device-link",
            "device.o",
            "-L" + str(lib),
            "-o",
            "link.o",
        ],
        folder,
        "link.log",
    )
    command(["cuobjdump", "-sass", "link.o"], folder, "decoder.sass")
    command(["cuobjdump", "-res-usage", "link.o"], folder, "resource.txt")
    command(["cuobjdump", "-xelf", "all", "link.o"], folder, "image.log")
    require(
        list(folder.glob("*.cubin")) == [folder / "link.1.sm_120.cubin"], "unexpected architecture"
    )
    return lib


def compile_host(folder, flags, cuda, lib):
    import pybind11

    require(pybind11.__version__ == "3.1.0", "use pybind11==3.1.0")
    so = folder / ("_wmk" + sysconfig.get_config_var("EXT_SUFFIX"))
    command(
        [
            "c++",
            "-O3",
            "-DNDEBUG",
            "-std=c++17",
            "-fPIC",
            "-fvisibility=hidden",
            *flags,
            "-I" + str(pybind11.get_include()),
            "-I" + sysconfig.get_paths()["include"],
            "-I" + str(cuda / "include"),
            "-shared",
            "csrc/bindings.cpp",
            "device.o",
            "link.o",
            "-L" + str(lib),
            "-lcudart",
            "-o",
            so.name,
        ],
        folder,
        "host.log",
    )
    spec = importlib.util.spec_from_file_location(folder.name + "._wmk", so)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(hasattr(module, "Plan"), "host import failed")
    command(["cuobjdump", "-xelf", "all", so.name], folder, "loaded.log")
    (image,) = folder.glob("_wmk*.cubin")
    require(
        image.name.endswith(".1.sm_120.cubin")
        and digest(image) == digest(folder / "link.1.sm_120.cubin"),
        "wrong or multiple linked images",
    )
    return digest(so)


def instructions(path):
    (part,) = [
        s
        for s in path.read_text().split("Function : ")
        if "wmk_decoder_rangeILi1280ELi64" in s[:100]
    ]
    return re.findall(r"/\*([0-9a-f]+)\*/\s+(?:@!?P\d+\s+)?([A-Z][^;\n]+);", part)


def audit(name, folder):
    ins = instructions(folder / "decoder.sass")
    counts = Counter(op.split()[0] for _, op in ins)
    require(len(ins) > 1000 and counts["MEMBAR.ALL.GPU"] == 11, "check barrier sites")
    res = next(
        x
        for x in (folder / "resource.txt").read_text().split("Function ")
        if "wmk_decoder_rangeILi1280ELi64" in x[:100]
    )
    usage = {k.lower(): int(v) for k, v in re.findall(r"([A-Z]+):(\d+)", res)}
    require(usage["reg"] > 0 and usage["shared"] > 0, "missing resource report")
    require("spill stores" in (folder / "device.log").read_text(), "need ptxas verbose logging")
    checks = re.findall(
        r"(\d+) bytes spill stores, (\d+) bytes spill loads", (folder / "device.log").read_text()
    )
    require(checks and all(a == b == "0" for a, b in checks), "spilled device code")
    prior = json.loads((REPO / "results/optimized/sass.json").read_text())
    ops = dict(sorted(counts.items()))
    _, depth, _ = ARMS[name]
    copies = sum(count for op, count in ops.items() if op.startswith("LDGSTS."))
    require(usage["local"] == usage["stack"] == 0, "unexpected stack frame")
    if depth:
        require(
            copies >= depth + 1 and copies == counts["LDGDEPBAR"] and counts["DEPBAR.LE"] >= 2,
            "asynchronous schedule missing",
        )
    else:
        require(not copies, "unexpected asynchronous traffic")
    return dict(
        arm=name,
        source={f: digest(folder / "csrc" / f) for f in ORIGINAL},
        cubin_sha256=digest(folder / "link.1.sm_120.cubin"),
        instructions=len(ins),
        opcodes=ops,
        usage=usage,
        spill_free=True,
        historical_opcode_histogram=ops == prior["opcodes"],
        sass_sha256=digest(folder / "decoder.sass"),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument(
        "--device-only", action="store_true", help="do not compile host Python bindings"
    )
    args = ap.parse_args()
    dest = args.build.resolve()
    require(
        not dest.is_relative_to(REPO) and len(set(args.arms)) == len(args.arms),
        "fresh external workspace and distinct builds required",
    )
    require(
        platform.system() == "Linux"
        and platform.machine() == "x86_64"
        and sys.version_info[:2] == (3, 12),
        "requires x86-64 Linux and CPython 3.12",
    )
    nvcc = Path(shutil.which("nvcc")).resolve()
    cuda = nvcc.parent.parent
    require(
        not any(os.environ.get(x) for x in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")),
        "unexpected build override",
    )
    version = subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-2:]
    require("V13.2.86" in version[0], "use CUDA 13.2.86")
    dest.mkdir(parents=True, exist_ok=False)
    manifest = dict(nvcc=version, ordered=ORDERED, base=ORIGINAL, arms={})
    for name in args.arms:
        folder = dest / name
        flags = prepare(name, folder)
        lib = compile_device(folder, flags, cuda)
        record = audit(name, folder)
        if not args.device_only:
            record["binary_sha256"] = compile_host(folder, flags, cuda, lib)
        manifest["arms"][name] = record
        print(
            name,
            record["instructions"],
            record["usage"],
            record.get("binary_sha256", "device only"),
            flush=True,
        )
    (dest / "build.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
