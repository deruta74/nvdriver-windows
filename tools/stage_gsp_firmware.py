#!/usr/bin/env python3
"""Stages local NVIDIA DriverStore GSP/FMC/Bootloader firmware for live GB202 bring-up.

Reads the locally installed stock NVIDIA DriverStore package on the host machine
(`C:\\Windows\\System32\\DriverStore\\FileRepository\\nv_dispi.inf_amd64_*\\`) and writes
the following runtime firmware artifacts into `C:\\Windows\\System32\\drivers\\`:

  1. `gsp_ga10x.bin`        - Direct copy of the DriverStore GSP-RM ELF64 image.
  2. `fmc_gb202.bin`        - Clean ELF32 container (`image`, `hash`, `publickey`, `signature`)
                              extracted from the local `nvlddmkm.sys` GB202 PROD GSP-FMC
                              `BINDATA_ARCHIVE` (SHA-384 verified against `image`).
  3. `bootloader_gb202.bin` - `nvfw_bin_hdr` + `RM_RISCV_UCODE_DESC` + RISC-V bootloader image
                              extracted from the local `nvlddmkm.sys` GB202 PROD bootloader
                              `BINDATA_ARCHIVE`.
  4. `ucodes_ga10x.bin`     - Direct copy of the secondary microcode archive, when present.

NEVER commits or writes proprietary firmware into the repository tree.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import shutil
import struct
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class PeImage:
    def __init__(self, data: bytes) -> None:
        self.data = data
        pe_off = struct.unpack_from("<I", data, 0x3C)[0]
        if data[pe_off : pe_off + 4] != b"PE\0\0":
            raise ValueError("Invalid PE signature")
        nsec = struct.unpack_from("<H", data, pe_off + 6)[0]
        opt_sz = struct.unpack_from("<H", data, pe_off + 20)[0]
        self.image_base = struct.unpack_from("<Q", data, pe_off + 24 + 24)[0]
        sec_off = pe_off + 24 + opt_sz
        self.sections: List[Tuple[str, int, int, int, int]] = []
        for i in range(nsec):
            o = sec_off + i * 40
            name = data[o : o + 8].rstrip(b"\0").decode("ascii", "replace")
            vsz, rva, rsz, raw = struct.unpack_from("<IIII", data, o + 8)
            self.sections.append((name, rva, vsz, raw, rsz))

    def va_to_off(self, va: int) -> Optional[int]:
        rva = va - self.image_base
        if rva < 0:
            return None
        for _, srva, svsz, sraw, srsz in self.sections:
            if srva <= rva < srva + max(svsz, srsz):
                off = sraw + (rva - srva)
                if 0 <= off < len(self.data):
                    return off
        return None

    def read_bindata_storage(self, psto_va: int) -> Optional[bytes]:
        off = self.va_to_off(psto_va)
        if off is None or off + 20 > len(self.data):
            return None
        actual_sz, comp_sz, pdata_va, flags = struct.unpack_from("<IIQI", self.data, off)
        if actual_sz == 0 or actual_sz > 0x400000:
            return None
        doff = self.va_to_off(pdata_va)
        if doff is None:
            return None
        if flags & 1:
            if comp_sz == 0 or doff + comp_sz > len(self.data):
                return None
            try:
                out = zlib.decompressobj(-15).decompress(self.data[doff : doff + comp_sz])
            except zlib.error:
                return None
            return out if len(out) == actual_sz else None
        if doff + actual_sz > len(self.data):
            return None
        return self.data[doff : doff + actual_sz]

    def read_bindata_archive(self, archive_va: int) -> Optional[Dict[int, bytes]]:
        off = self.va_to_off(archive_va)
        if off is None or off + 8 > len(self.data):
            return None
        entry_num, pad = struct.unpack_from("<II", self.data, off)
        if pad != 0 or not (1 <= entry_num <= 16):
            return None
        if off + 8 + entry_num * 16 > len(self.data):
            return None
        out: Dict[int, bytes] = {}
        for i in range(entry_num):
            label, pad2, psto_va = struct.unpack_from("<IIQ", self.data, off + 8 + i * 16)
            if pad2 != 0:
                return None
            blob = self.read_bindata_storage(psto_va)
            if blob is None:
                return None
            out[label] = blob
        return out


def find_gb202_hal_archives(pe: PeImage) -> Tuple[Dict[int, bytes], Dict[int, bytes]]:
    """Locates GB202 PROD GSP-FMC and RISC-V bootloader archives via KernelGsp HAL init."""
    # Search primary `.text` section for `lea <reg>, [rip+disp32]` targeting tiny getter stubs
    # `48 8d 05 <disp32> c3` (`lea rax, [rip+disp32]; ret`) whose returned BINDATA_ARCHIVE
    # matches GB202 FMC (`0x23/0x17/0x34/0x39`) or GB202 RISC-V bootloader (`0x25/0x13/0x27/0x14`)
    # and is assigned immediately after a `cmp <reg>, 4; ja` (`GB202..GB207`) dispatch.
    _, t_rva, _, t_raw, t_rsz = pe.sections[0]
    text = pe.data[t_raw : t_raw + t_rsz]

    fmc_candidates: List[Tuple[int, int, Dict[int, bytes]]] = []
    bl_candidates: List[Tuple[int, int, Dict[int, bytes]]] = []

    pos = 0
    while True:
        pos = text.find(b"\x48\x8d\x05", pos)
        if pos == -1 or pos + 8 > len(text):
            break
        if text[pos + 7] == 0xC3:
            stub_va = pe.image_base + t_rva + pos
            disp = struct.unpack_from("<i", text, pos + 3)[0]
            arch_va = stub_va + 7 + disp
            arch = pe.read_bindata_archive(arch_va)
            if arch is not None:
                keys = set(arch.keys())
                if {0x23, 0x17, 0x34, 0x39}.issubset(keys):
                    if (
                        len(arch[0x17]) == 48
                        and len(arch[0x34]) == 97
                        and len(arch[0x39]) == 96
                        and hashlib.sha384(arch[0x23]).digest() == arch[0x17]
                    ):
                        fmc_candidates.append((stub_va, arch_va, arch))
                elif {0x27, 0x14}.issubset(keys) and len(arch[0x14]) >= 0x34:
                    desc_ver = struct.unpack_from("<I", arch[0x14], 0)[0]
                    if desc_ver >= 5 and len(arch[0x27]) >= 0x10000:
                        bl_candidates.append((stub_va, arch_va, arch))
        pos += 1

    def referenced_in_gb202_dispatch(stub_va: int, target_slot: int) -> bool:
        """Checks whether `stub_va` is loaded by `lea reg, [rip+disp]` near a GB202 `cmp reg, 4`
        and stored into `KernelGsp` HAL slot `target_slot` (directly or via short `jmp rel8`)."""
        slot_bytes = struct.pack("<I", target_slot)
        p = 0
        while True:
            p = text.find(b"\x48\x8d", p)
            if p == -1 or p + 7 > len(text):
                break
            modrm = text[p + 2]
            if (modrm & 0xC7) == 0x05:
                disp = struct.unpack_from("<i", text, p + 3)[0]
                ins_va = pe.image_base + t_rva + p
                if ins_va + 7 + disp == stub_va:
                    window = text[max(0, p - 12) : p]
                    # GB202..GB207 HAL switch: `ff c8 83 f8 04` (`dec eax; cmp eax, 4`)
                    has_cmp4 = b"\xff\xc8\x83\xf8\x04" in window
                    if has_cmp4:
                        after = text[p + 7 : p + 32]
                        if slot_bytes in after:
                            return True
                        # Follow single short `jmp rel8` (`eb xx`) to the shared slot store.
                        if len(after) >= 2 and after[0] == 0xEB:
                            rel8 = struct.unpack_from("<b", after, 1)[0]
                            jmp_dst = p + 7 + 2 + rel8
                            if 0 <= jmp_dst < len(text) - 24:
                                if slot_bytes in text[jmp_dst : jmp_dst + 24]:
                                    return True
            p += 1
        return False

    gb202_fmc = [c for c in fmc_candidates if referenced_in_gb202_dispatch(c[0], 0x7D0)]
    gb202_bl = [c for c in bl_candidates if referenced_in_gb202_dispatch(c[0], 0x790)]

    if len(gb202_fmc) != 1:
        raise RuntimeError(
            f"Expected exactly 1 GB202 PROD FMC archive, found {len(gb202_fmc)} "
            f"(total FMC candidates: {len(fmc_candidates)})"
        )
    if len(gb202_bl) != 1:
        raise RuntimeError(
            f"Expected exactly 1 GB202 PROD bootloader archive, found {len(gb202_bl)} "
            f"(total BL candidates: {len(bl_candidates)})"
        )

    print(f"Resolved GB202 PROD FMC archive @ {hex(gb202_fmc[0][1])} (stub {hex(gb202_fmc[0][0])})")
    print(f"Resolved GB202 PROD Bootloader archive @ {hex(gb202_bl[0][1])} (stub {hex(gb202_bl[0][0])})")
    return gb202_fmc[0][2], gb202_bl[0][2]


def build_elf32_fmc(image: bytes, digest: bytes, pkey: bytes, sig: bytes) -> bytes:
    """Packs `(image, hash, publickey, signature)` into the ELF32 layout parsed by `fsp::parse_fmc`."""
    sections = [
        (b"image", image),
        (b"hash", digest),
        (b"publickey", pkey),
        (b"signature", sig),
    ]
    shstrtab = bytearray(b"\0")
    name_offsets: List[int] = []
    for name, _ in sections:
        name_offsets.append(len(shstrtab))
        shstrtab.extend(name + b"\0")
    shstrtab_name_off = len(shstrtab)
    shstrtab.extend(b".shstrtab\0")

    ehdr_size = 52
    shnum = 1 + len(sections) + 1  # null + 4 payload + .shstrtab
    shstrndx = shnum - 1

    body = bytearray()
    sec_meta: List[Tuple[int, int, int]] = []  # (name_off, file_off, size)
    for (name_off, (_, payload)) in zip(name_offsets, sections):
        while (ehdr_size + len(body)) % 16 != 0:
            body.append(0)
        file_off = ehdr_size + len(body)
        body.extend(payload)
        sec_meta.append((name_off, file_off, len(payload)))

    shstr_off = ehdr_size + len(body)
    body.extend(shstrtab)
    while (ehdr_size + len(body)) % 4 != 0:
        body.append(0)
    shoff = ehdr_size + len(body)

    # ELF32 little-endian header (`e_ident[0..4] = 0x7fELF`, class=1, data=1, version=1)
    ehdr = struct.pack(
        "<16sHHIIIIIHHHHHH",
        b"\x7fELF\x01\x01\x01" + b"\0" * 9,
        1,          # ET_REL
        0,          # EM_NONE
        1,          # EV_CURRENT
        0,          # e_entry
        0,          # e_phoff
        shoff,      # e_shoff
        0,          # e_flags
        ehdr_size,  # e_ehsize
        0,          # e_phentsize
        0,          # e_phnum
        40,         # e_shentsize
        shnum,      # e_shnum
        shstrndx,   # e_shstrndx
    )
    assert len(ehdr) == ehdr_size

    shdrs = bytearray(40)  # SHT_NULL
    for name_off, file_off, size in sec_meta:
        shdrs.extend(struct.pack("<IIIIIIIIII", name_off, 1, 0, 0, file_off, size, 0, 0, 16, 0))
    shdrs.extend(
        struct.pack("<IIIIIIIIII", shstrtab_name_off, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)
    )
    return bytes(ehdr) + bytes(body) + bytes(shdrs)


def build_nvfw_bootloader(desc: bytes, image: bytes) -> bytes:
    """Packs `(RM_RISCV_UCODE_DESC, image)` into the `nvfw_bin_hdr` layout parsed by `parse_riscv_bootloader`."""
    hdr_off = 0x20
    data_off = (hdr_off + len(desc) + 0x1F) & ~0x1F
    total_size = data_off + len(image)
    hdr = struct.pack("<IIIIIIII", 0x10DE, 1, total_size, hdr_off, data_off, len(image), 0, 0)
    pad = b"\0" * (data_off - hdr_off - len(desc))
    return hdr + desc + pad + image


def locate_driver_store(override: Optional[str]) -> Path:
    if override:
        p = Path(override)
        if not p.is_dir():
            raise FileNotFoundError(f"DriverStore path not found: {p}")
        return p
    dirs = sorted(
        d
        for d in glob.glob(r"C:\Windows\System32\DriverStore\FileRepository\nv_dispi.inf_amd64_*")
        if os.path.isdir(d)
    )
    if not dirs:
        raise FileNotFoundError("No NVIDIA nv_dispi.inf_amd64_* package found in Windows DriverStore")
    return Path(dirs[-1])


def replace_firmware(staged_dir: Path, out_dir: Path, filenames: list[str]) -> None:
    backup_dir = staged_dir / "previous"
    backup_dir.mkdir()
    replaced = []
    try:
        for name in filenames:
            dst = out_dir / name
            backup = backup_dir / name
            if dst.exists():
                shutil.copy2(dst, backup)
            (staged_dir / name).replace(dst)
            replaced.append((dst, backup))
    except (OSError, KeyboardInterrupt):
        rollback_failed = False
        for dst, backup in reversed(replaced):
            try:
                if backup.exists():
                    backup.replace(dst)
                else:
                    dst.unlink()
            except OSError as rollback_error:
                rollback_failed = True
                print(f"Could not restore {dst}: {rollback_error}", file=sys.stderr)
        if rollback_failed:
            recovery_dir = staged_dir.with_name(f"{staged_dir.name}-recovery")
            backup_dir.replace(recovery_dir)
            print(f"Previous firmware backups are in {recovery_dir}", file=sys.stderr)
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--driver-store", help="Path to local DriverStore nv_dispi.inf_amd64_* folder")
    ap.add_argument(
        "--out-dir",
        default=r"C:\Windows\System32\drivers",
        help="Runtime destination directory (default: C:\\Windows\\System32\\drivers)",
    )
    args = ap.parse_args()

    store_dir = locate_driver_store(args.driver_store)
    out_dir = Path(args.out_dir)

    gsp_src = store_dir / "gsp_ga10x.bin"
    sys_src = store_dir / "nvlddmkm.sys"
    if not gsp_src.is_file() or not sys_src.is_file():
        raise FileNotFoundError(f"Missing gsp_ga10x.bin or nvlddmkm.sys in {store_dir}")
    ucodes_src = store_dir / "ucodes_ga10x.bin"
    ucodes_dst = out_dir / ucodes_src.name
    has_ucodes = ucodes_src.is_file()
    if not has_ucodes and ucodes_dst.exists():
        ap.error(
            f"{store_dir} has no {ucodes_src.name}, but {ucodes_dst} already exists. "
            "Use a fresh --out-dir to avoid mixing firmware packages."
        )

    print(f"Source DriverStore: {store_dir}")
    pe = PeImage(sys_src.read_bytes())
    fmc_arch, bl_arch = find_gb202_hal_archives(pe)

    fmc_elf = build_elf32_fmc(fmc_arch[0x23], fmc_arch[0x17], fmc_arch[0x34], fmc_arch[0x39])
    bl_nvfw = build_nvfw_bootloader(bl_arch[0x14], bl_arch[0x27])

    desc_ver, = struct.unpack_from("<I", bl_arch[0x14], 0)
    man_off, = struct.unpack_from("<I", bl_arch[0x14], 0x20)
    dat_off, = struct.unpack_from("<I", bl_arch[0x14], 0x28)
    cod_off, = struct.unpack_from("<I", bl_arch[0x14], 0x30)
    print(
        f"Bootloader desc v{desc_ver}: manifest={hex(man_off)} data={hex(dat_off)} "
        f"code={hex(cod_off)} image={len(bl_arch[0x27])} B"
    )

    filenames = [gsp_src.name, "fmc_gb202.bin", "bootloader_gb202.bin"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as temporary_dir:
        staged_dir = Path(temporary_dir)
        shutil.copy2(gsp_src, staged_dir / gsp_src.name)
        (staged_dir / "fmc_gb202.bin").write_bytes(fmc_elf)
        (staged_dir / "bootloader_gb202.bin").write_bytes(bl_nvfw)
        if has_ucodes:
            shutil.copyfile(ucodes_src, staged_dir / ucodes_src.name)
            filenames.append(ucodes_src.name)
        else:
            print(f"Optional {ucodes_src.name} is absent from {store_dir}", file=sys.stderr)

        replace_firmware(staged_dir, out_dir, filenames)

    for name in filenames:
        p = out_dir / name
        raw = p.read_bytes()
        print(f"Staged {p} ({len(raw)} bytes, SHA-256: {hashlib.sha256(raw).hexdigest()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
