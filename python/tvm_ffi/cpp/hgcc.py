# Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
"""nvcc-to-hgcc flag conversion for the SAIL (hgcc) GPU backend."""

from __future__ import annotations

import re

# nvcc -> hgcc option map. Keys: short (lookup alias), map_to (replacement
# flag(s)), needs_ignore, needs_value, value_map. Unmatched flags pass through.
NVCC_HGCC_OPTIONS: dict[str, dict] = {
    "--cubin": {"short": "-cubin", "map_to": "-hgbin"},
    "--ptx": {"short": "-ptx", "map_to": "-hgbin"},
    "--cuda": {"short": "-cuda", "map_to": "-hggc"},
    "--extended-lambda": {
        "short": "-extended-lambda",
        "map_to": ["--extended-lambda", "-D__CUDACC_EXTENDED_LAMBDA__"],
    },
    "--expt-extended-lambda": {
        "short": "-expt-extended-lambda",
        "map_to": ["--extended-lambda", "-D__CUDACC_EXTENDED_LAMBDA__"],
    },
    "--device-debug": {"short": "-G", "map_to": ["-G", "-D__CUDACC_DEBUG__"]},
    "--device-w": {"short": "-dw", "map_to": ["-c", "-rdc=false"]},
    "--nvlink-options": {"short": "-Xnvlink", "map_to": "--hglink-options", "needs_value": True},
    "--fatbin-options": {
        "short": "-Xfatbin",
        "map_to": "--hgfatbinary-options",
        "needs_value": True,
    },
    "--forward-unknown-opts": {
        "short": "-forward-unknown-opts",
        "map_to": ["--forward-unknown-to-host-linker", "--forward-unknown-to-host-compiler"],
    },
    "--relocatable-link": {"short": "-r", "map_to": "-r"},
    "--compiler-options": {"short": "-Xcompiler", "map_to": "-Xcompiler", "needs_value": True},
    "--linker-options": {"short": "-Xlinker", "map_to": "-Xlinker", "needs_value": True},
    "--archive-options": {"short": "-Xarchive", "map_to": "-Xarchive", "needs_value": True},
    "-mllvm": {"map_to": "-Xllvm", "needs_value": True},
    "--dopt": {
        "short": "-dopt",
        "map_to": "-dopt",
        "needs_value": True,
        "value_map": {"off": 0, "on": 3},
    },
    "--ptxas-options": {
        "short": "-Xptxas",
        "map_to": "--llvm-options",
        "needs_value": True,
        "value_map": {
            "-warn-spills": "-ppu-warn-spills",
            "--warn-on-spills": "-ppu-warn-spills",
            "--warn-on-double-precision-use": "-ppu-warn-double-usage",
            "-warn-double-usage": "-ppu-warn-double-usage",
            "--warn-on-local-memory-usage": "-ppu-warn-lmem-usage",
            "-warn-lmem-usage": "-ppu-warn-lmem-usage",
            "-suppress-stack-size-warning": "-ppu-suppress-stack-size-warning",
            "--suppress-stack-size-warning": "-ppu-suppress-stack-size-warning",
            "--def-load-cache=ca": "-ppu-dlcm=0",
            "--def-load-cache=cg": "-ppu-dlcm=2",
            "--def-load-cache=cv": "-ppu-dlcm=3",
            "--def-load-cache=cs": "-ppu-dlcm=4",
            "--def-load-cache=lu": "-ppu-dlcm=5",
            "--def-load-cache=wb": "-ppu-dlcm=0",
            "--def-load-cache=wt": "-ppu-dlcm=3",
            "-dlcm=ca": "-ppu-dlcm=0",
            "-dlcm=cg": "-ppu-dlcm=2",
            "-dlcm=cv": "-ppu-dlcm=3",
            "-dlcm=cs": "-ppu-dlcm=4",
            "-dlcm=lu": "-ppu-dlcm=5",
            "-dlcm=wb": "-ppu-dlcm=0",
            "-dlcm=wt": "-ppu-dlcm=3",
            "--def-store-cache=ca": "-ppu-dscm=0",
            "--def-store-cache=cg": "-ppu-dscm=2",
            "--def-store-cache=cv": "-ppu-dscm=3",
            "--def-store-cache=cs": "-ppu-dscm=4",
            "--def-store-cache=lu": "-ppu-dscm=5",
            "--def-store-cache=wb": "-ppu-dscm=0",
            "--def-store-cache=wt": "-ppu-dscm=3",
            "-dscm=ca": "-ppu-dscm=0",
            "-dscm=cg": "-ppu-dscm=2",
            "-dscm=cv": "-ppu-dscm=3",
            "-dscm=cs": "-ppu-dscm=4",
            "-dscm=lu": "-ppu-dscm=5",
            "-dscm=wb": "-ppu-dscm=0",
            "-dscm=wt": "-ppu-dscm=3",
            "--force-load-cache=ca": "-ppu-flcm=0",
            "--force-load-cache=cg": "-ppu-flcm=2",
            "--force-load-cache=cv": "-ppu-flcm=3",
            "--force-load-cache=cs": "-ppu-flcm=4",
            "--force-load-cache=lu": "-ppu-flcm=5",
            "--force-load-cache=wb": "-ppu-flcm=0",
            "--force-load-cache=wt": "-ppu-flcm=3",
            "-flcm=ca": "-ppu-flcm=0",
            "-flcm=cg": "-ppu-flcm=2",
            "-flcm=cv": "-ppu-flcm=3",
            "-flcm=cs": "-ppu-flcm=4",
            "-flcm=lu": "-ppu-flcm=5",
            "-flcm=wb": "-ppu-flcm=0",
            "-flcm=wt": "-ppu-flcm=3",
            "--force-store-cache=ca": "-ppu-fscm=0",
            "--force-store-cache=cg": "-ppu-fscm=2",
            "--force-store-cache=cv": "-ppu-fscm=3",
            "--force-store-cache=cs": "-ppu-fscm=4",
            "--force-store-cache=lu": "-ppu-fscm=5",
            "--force-store-cache=wb": "-ppu-fscm=0",
            "--force-store-cache=wt": "-ppu-fscm=3",
            "-fscm=ca": "-ppu-fscm=0",
            "-fscm=cg": "-ppu-fscm=2",
            "-fscm=cv": "-ppu-fscm=3",
            "-fscm=cs": "-ppu-fscm=4",
            "-fscm=lu": "-ppu-fscm=5",
            "-fscm=wb": "-ppu-fscm=0",
            "-fscm=wt": "-ppu-fscm=3",
            "--verbose": {"needs_ignore": True},
            "-v": {"needs_ignore": True},
            "-disable-optimizer-consts": {"needs_ignore": True},
            "--disable-optimizer-consts": {"needs_ignore": True},
        },
    },
    "--no-display-error-number": {"short": "-no-err-no", "needs_ignore": True},
    "--no-align-double": {"needs_ignore": True},
    "--source-in-ptx": {"short": "-src-in-ptx", "needs_ignore": True},
    "--extra-device-vectorization": {"short": "-extra-device-vectorization", "needs_ignore": True},
    "--target-directory": {
        "short": "-target-dir",
        "needs_ignore": True,
        "needs_value": True,
    },
    "--diag-suppress": {"short": "-diag-suppress", "needs_ignore": True, "needs_value": True},
    "--cudafe-options": {"short": "-Xcudafe", "needs_ignore": True, "needs_value": True},
    "--objdir-as-tempdir": {"short": "-objtemp", "needs_ignore": True},
    "--Ofast-compil": {"short": "-ofc", "needs_ignore": True},
    "--gen-opt-lto": {"short": "-gen-opt-lto", "needs_ignore": True},
    "--no-host-device-initializer-list": {"short": "-nohdinitlist", "needs_ignore": True},
    "--no-host-device-move-forward": {"short": "-nohdmoveforward", "needs_ignore": True},
    "--device-entity-has-hidden-visibility": {
        "short": "-device-entity-has-hidden-visibility",
        "needs_ignore": True,
        "needs_value": True,
    },
    "--dont-use-profile": {"short": "-noprof", "needs_ignore": True},
    "--split-compile": {"short": "-split-compile", "needs_ignore": True, "needs_value": True},
    "--split-compile-extended": {
        "short": "-split-compile-extended",
        "needs_ignore": True,
        "needs_value": True,
    },
    "--fdevice-syntax-only": {"short": "-fdevice-syntax-only", "needs_ignore": True},
    "--fdevice-time-trace": {
        "short": "-fdevice-time-trace",
        "needs_ignore": True,
        "needs_value": True,
    },
    "--time": {"short": "-time", "needs_ignore": True, "needs_value": True},
    "--entries": {"short": "-e", "needs_ignore": True, "needs_value": True},
    "--Wext-lambda-captures-this": {"short": "-Wext-lambda-captures-this", "needs_ignore": True},
    "--Wno-deprecated-declarations": {
        "short": "-Wno-deprecated-declarations",
        "needs_ignore": True,
    },
    "--Wno-deprecated-gpu-targets": {"short": "-Wno-deprecated-gpu-targets", "needs_ignore": True},
    "--extensible-whole-program": {"short": "-ewp", "needs_ignore": True},
    "--display-error-number": {"short": "-err-no", "needs_ignore": True},
    "--diag-error": {"short": "-diag-error", "needs_ignore": True, "needs_value": True},
    "--diag-warn": {"short": "-diag-warn", "needs_ignore": True, "needs_value": True},
    "--host-linker-script": {"short": "-hls", "needs_ignore": True, "needs_value": True},
    "--augment-host-linker-script": {"short": "-aug-hls", "needs_ignore": True},
    "--brief-diagnostic": {"short": "-brief-diag", "needs_ignore": True, "needs_value": True},
    "--jump-table-density": {"short": "-jtd", "needs_ignore": True, "needs_value": True},
    "--relocatable-ptx": {"short": "-reloc-ptx", "needs_ignore": True},
    "--device-stack-protector": {
        "short": "-device-stack-protector",
        "needs_ignore": True,
        "needs_value": True,
    },
    "--frandom-seed": {"short": "-frandom-seed", "needs_ignore": True, "needs_value": True},
    "--sanitize": {"short": "-sanitize", "needs_ignore": True, "needs_value": True},
    "--jobserver": {"short": "-jobserver", "needs_ignore": True},
    "--allow-unsupported-compiler": {"short": "-allow-unsupported-compiler", "needs_ignore": True},
    "--cudadevrt": {"short": "-cudadevrt", "needs_ignore": True, "needs_value": True},
    "--no-hggc-embed-bc": {"short": "-no-hggc-embed-bc", "needs_ignore": True},
    "--options-file": {"short": "-optf", "needs_ignore": True},
}

_FLAG_MAP: dict[str, dict] = {}
for _long, _entry in NVCC_HGCC_OPTIONS.items():
    _FLAG_MAP[_long] = _entry
    _short = _entry.get("short")
    if _short:
        _FLAG_MAP[_short] = _entry


def cuda_arch_to_ppu(arch: str) -> str:
    """Map a CUDA compute capability like "8.0" to the Zhenwu PPU arch name (ppu_XX); ppu_*/vm_* names pass through."""
    if arch.startswith(("ppu_", "vm_")):
        return arch
    match = re.match(r"(\d+)\.(\d+)", arch)
    if match is None:
        raise ValueError(
            f"Invalid Zhenwu PPU architecture: {arch!r}. Expected a CUDA compute capability "
            "(e.g. '8.9') or a Zhenwu PPU architecture name (e.g. 'ppu_15')."
        )
    major, minor = int(match.group(1)), int(match.group(2))
    if major == 8 and minor in (0, 6):
        return "ppu_10"
    if (major == 8 and minor == 9) or major == 9:
        return "ppu_15"
    return "ppu_10"


def convert_nvcc_flags_to_hgcc(flags: list[str]) -> list[str]:  # noqa: PLR0912, PLR0915
    """Convert nvcc-style flags to hgcc flags (drop/replace per table; merge arch flags into one)."""
    result: list[str] = []
    # hgcc takes all target arches in one comma-separated --gpu-architecture flag.
    ppu_arches: list[str] = []
    i = 0
    while i < len(flags):
        flag = flags[i]
        opt, eq, val = flag.partition("=")
        if opt in ("-gencode", "--gpu-code", "--gpu-architecture", "-arch"):
            if eq:
                arch_val = val
            elif i + 1 < len(flags):
                arch_val = flags[i + 1]
                i += 1
            else:
                i += 1
                continue
            if opt in ("-gencode", "--gpu-code"):
                gencode_match = re.search(r"(?:sm_|compute_)(\d+)(\d)", arch_val)
                if gencode_match is None:
                    raise ValueError(f"Invalid gencode value: {arch_val!r}")
                arch_val = f"{gencode_match.group(1)}.{gencode_match.group(2)}"
            else:
                sm_match = re.match(r"(?:sm_|compute_)(\d+)(\d)", arch_val)
                if sm_match is not None:
                    arch_val = f"{sm_match.group(1)}.{sm_match.group(2)}"
            ppu_arches.append(cuda_arch_to_ppu(arch_val))
            i += 1
            continue

        entry = _FLAG_MAP.get(opt)
        if entry is None:
            result.append(flag)
            i += 1
            continue
        if entry.get("needs_ignore"):
            if entry.get("needs_value") and not eq and i + 1 < len(flags):
                i += 2
            else:
                i += 1
            continue
        mapped = entry.get("map_to")
        if mapped is None:
            result.append(flag)
            i += 1
            continue
        mapped_list = mapped if isinstance(mapped, list) else [mapped]
        if not entry.get("needs_value"):
            result.extend(mapped_list)
            i += 1
            continue
        if eq:
            raw_value = val
        elif i + 1 < len(flags):
            raw_value = flags[i + 1]
            i += 1
        else:
            raw_value = ""
        value_map = entry.get("value_map")
        if value_map and raw_value in value_map:
            mapped_value = value_map[raw_value]
            if isinstance(mapped_value, dict) and mapped_value.get("needs_ignore"):
                i += 1
                continue
            result.extend(mapped_list)
            result.append(str(mapped_value))
        else:
            result.extend(mapped_list)
            if raw_value:
                result.append(raw_value)
        i += 1

    if ppu_arches:
        unique_arches = list(dict.fromkeys(ppu_arches))
        result.append(f"--gpu-architecture={','.join(unique_arches)}")
    return result
