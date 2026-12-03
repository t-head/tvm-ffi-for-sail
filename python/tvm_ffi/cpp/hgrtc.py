# Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
"""HGRTC (SAIL runtime compilation) bindings: compile source for the Zhenwu PPU to HGBIN via ctypes on libhgrtc.so."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from pathlib import Path

from tvm_ffi.cpp.extension import _find_ppu_home

HGRTC_SUCCESS = 0

_HGRTC: ctypes.CDLL | None = None

_HGRTC_PROTOTYPES = {
    "hgrtcCreateProgram": (
        [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
        ],
        ctypes.c_int,
    ),
    "hgrtcCompileProgram": (
        [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ],
        ctypes.c_int,
    ),
    "hgrtcGetProgramLogSize": (
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ],
        ctypes.c_int,
    ),
    "hgrtcGetProgramLog": (
        [
            ctypes.c_void_p,
            ctypes.c_char_p,
        ],
        ctypes.c_int,
    ),
    "hgrtcGetHGBINSize": (
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ],
        ctypes.c_int,
    ),
    "hgrtcGetHGBIN": (
        [
            ctypes.c_void_p,
            ctypes.c_char_p,
        ],
        ctypes.c_int,
    ),
    "hgrtcDestroyProgram": (
        [
            ctypes.POINTER(ctypes.c_void_p),
        ],
        ctypes.c_int,
    ),
    "hgrtcGetErrorString": (
        [
            ctypes.c_int,
        ],
        ctypes.c_char_p,
    ),
}


def _hgrt_lib_candidates() -> list[Path]:
    """Candidate paths for libhgrtc.so under the SAIL SDK home."""
    home = Path(_find_ppu_home())
    return [
        home / "lib" / "libhgrtc.so",
        home / "lib" / "libhgrtc.so.1.0",
        home / "lib64" / "libhgrtc.so",
    ]


def _load_hgrtc() -> ctypes.CDLL:
    """Locate libhgrtc.so and bind the hgrtc.h prototypes."""
    lib: ctypes.CDLL | None = None
    tried: list[str] = []
    for candidate in _hgrt_lib_candidates():
        if not candidate.exists():
            tried.append(str(candidate))
            continue
        try:
            lib = ctypes.CDLL(str(candidate))
            break
        except OSError as e:
            tried.append(f"{candidate} ({e})")
    # rpath-loaded fallback (e.g. LD_LIBRARY_PATH already points at the SDK)
    if lib is None:
        for soname in ("libhgrtc.so", "libhgrtc.so.1.0"):
            try:
                lib = ctypes.CDLL(soname)
                break
            except OSError:
                pass
    if lib is None:
        raise RuntimeError(
            "Could not load libhgrtc.so from the SAIL SDK. Please source the SDK "
            "envsetup.sh with the 'ppu' mode or set the PPU_SDK environment "
            f"variable. Tried: {', '.join(tried) or 'soname lookup only'}"
        )
    for name, (argtypes, restype) in _HGRTC_PROTOTYPES.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


def _get_hgrtc() -> ctypes.CDLL:
    global _HGRTC  # noqa: PLW0603
    if _HGRTC is None:
        _HGRTC = _load_hgrtc()
    return _HGRTC


def _check(lib: ctypes.CDLL, result: int, what: str) -> None:
    if result == HGRTC_SUCCESS:
        return
    name = lib.hgrtcGetErrorString(result)
    msg = f"{what} failed: {name.decode() if name else 'unknown'} (code {result})"
    raise RuntimeError(msg)


def _get_program_log(lib: ctypes.CDLL, prog: ctypes.c_void_p) -> str:
    log_size = ctypes.c_size_t(0)
    if lib.hgrtcGetProgramLogSize(prog, ctypes.byref(log_size)) != HGRTC_SUCCESS:
        return ""
    if log_size.value == 0:
        return ""
    buf = ctypes.create_string_buffer(log_size.value)
    if lib.hgrtcGetProgramLog(prog, buf) != HGRTC_SUCCESS:
        return ""
    return buf.value.decode("utf-8", errors="replace")


def hgrtc_compile(
    source: str,
    *,
    name: str = "kernel.cu",
    arch: str | None = None,
    extra_opts: Sequence[str] | None = None,
) -> bytes:
    """Compile C++ source for the Zhenwu PPU to HGBIN bytes via HGRTC."""
    lib = _get_hgrtc()

    prog = ctypes.c_void_p()
    create_result = lib.hgrtcCreateProgram(
        ctypes.byref(prog),
        source.encode(),
        name.encode(),
        0,
        None,
        None,
    )
    if create_result != HGRTC_SUCCESS:
        created_name = lib.hgrtcGetErrorString(create_result)
        raise RuntimeError(
            "Failed to create HGRTC program: "
            f"{created_name.decode() if created_name else 'unknown'} (code {create_result})"
        )
    try:
        opts: list[bytes] = []
        if arch is not None:
            opts.append(f"--gpu-architecture={arch}".encode())
        if extra_opts:
            opts.extend(opt.encode() if isinstance(opt, str) else opt for opt in extra_opts)
        opts_arr = (ctypes.c_char_p * len(opts))(*opts)
        result = lib.hgrtcCompileProgram(prog, len(opts), opts_arr)
        if result != HGRTC_SUCCESS:
            log = _get_program_log(lib, prog)
            msg = f"HGRTC compilation failed: {lib.hgrtcGetErrorString(result).decode()}"
            if log:
                msg += f"\n{log}"
            raise RuntimeError(msg)

        hgbin_size = ctypes.c_size_t(0)
        _check(
            lib,
            lib.hgrtcGetHGBINSize(prog, ctypes.byref(hgbin_size)),
            "Failed to get HGBIN size from HGRTC",
        )
        hgbin = ctypes.create_string_buffer(hgbin_size.value)
        _check(lib, lib.hgrtcGetHGBIN(prog, hgbin), "Failed to get HGBIN from HGRTC")
    finally:
        lib.hgrtcDestroyProgram(ctypes.byref(prog))

    return hgbin.raw
