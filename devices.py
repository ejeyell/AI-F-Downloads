"""Local Windows video adapters, in the order used by DirectML."""

import ctypes as ct
from dataclasses import dataclass
import logging
import sys
from uuid import UUID

from config import ENHANCE_FACE, ENHANCER_FILE, GPU_IDENTITY_REFINEMENT, HYBRID_VRAM_LIMIT_MB


def enhancement_available() -> bool:
    return ENHANCE_FACE and ENHANCER_FILE.is_file()


@dataclass(frozen=True)
class Device:
    name: str
    index: int | None = None
    vram_mb: int = 0

    @property
    def hybrid(self) -> bool:
        # Shared-memory adapters report only a small dedicated reservation.
        return self.index is not None and 512 < self.vram_mb <= HYBRID_VRAM_LIMIT_MB

    @property
    def label(self) -> str:
        if self.index is None:
            return "CPU · Standard"
        name = self.name.removesuffix(" Graphics").replace("GeForce ", "")
        if self.hybrid:
            return f"{name} + CPU · Hybrid"
        return f"{name} · Refined"

    @property
    def description(self) -> str:
        if self.index is None:
            return "CPU · Single-pass swap" + (" and enhancement" if enhancement_available() else "")
        if self.hybrid:
            return f"{self.name} · CPU swap, two-pass GPU enhancement"
        passes = "Two-pass" if GPU_IDENTITY_REFINEMENT > 0 else "Single-pass"
        details = ", two-pass enhancement" if enhancement_available() else ""
        return f"{self.name} · {passes} GPU swap{details}"


CPU = Device("CPU")


class _AdapterDesc(ct.Structure):
    _fields_ = [
        ("name", ct.c_wchar * 128),
        ("vendor", ct.c_uint32), ("device", ct.c_uint32),
        ("subsystem", ct.c_uint32), ("revision", ct.c_uint32),
        ("dedicated", ct.c_size_t), ("system", ct.c_size_t), ("shared", ct.c_size_t),
        ("luid", ct.c_uint32 * 2), ("flags", ct.c_uint32),
    ]


def _method(obj, slot, *argtypes):
    table = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p))).contents
    return ct.WINFUNCTYPE(ct.c_uint32, ct.c_void_p, *argtypes)(table[slot])


def _adapters():
    # IDXGIFactory1::EnumAdapters1 includes software devices. Skip those
    # without renumbering the hardware, since DirectML needs the DXGI index.
    factory = ct.c_void_p()
    iid = UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
    create = ct.WinDLL("dxgi.dll").CreateDXGIFactory1
    create.argtypes = [ct.c_char_p, ct.POINTER(ct.c_void_p)]
    if create(iid, ct.byref(factory)):
        raise OSError("DXGI factory unavailable")
    try:
        enumerate_adapter = _method(factory, 12, ct.c_uint32, ct.POINTER(ct.c_void_p))
        index = 0
        while True:
            adapter = ct.c_void_p()
            if enumerate_adapter(factory, index, ct.byref(adapter)):
                break
            try:
                desc = _AdapterDesc()
                get_desc = _method(adapter, 10, ct.POINTER(_AdapterDesc))
                if not get_desc(adapter, ct.byref(desc)) and not desc.flags & 2:
                    name = desc.name.replace("(R)", "").replace("(TM)", "")
                    yield Device(name, index, desc.dedicated // (1024 * 1024))
            finally:
                _method(adapter, 2)(adapter)  # IUnknown::Release
            index += 1
    finally:
        _method(factory, 2)(factory)


def devices() -> list[Device]:
    if sys.platform == "win32":
        try:
            return [CPU, *_adapters()]
        except OSError:
            logging.exception("Could not enumerate Windows GPUs")
    return [CPU]
