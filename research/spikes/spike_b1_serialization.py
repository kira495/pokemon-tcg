"""ADR-0005 spike B1: is the private State serializer actually CALLABLE?

A symbol string in .rodata proves nothing (the fork spike only had a
`strings` scan). B1 parses the ELF dynamic symbol table directly — pure
Python, no binutils in the container — to decide, per candidate symbol,
whether it is a GLOBAL, DEFINED, dynamically-exported function that
``dlsym`` can resolve, and confirms resolution via ctypes.

Restore-and-branch (B2) needs, at minimum, an exported callable pair: a way
to SERIALIZE a live State to bytes and a way to DESERIALIZE bytes back into
a State we can branch from. B1 verdict:

* GO   — both a serialize and a deserialize entry point are exported and
         dlsym-resolvable, AND a BinaryReader/BinaryWriter (or buffer)
         construction path is reachable.
* NO-GO — the deserializer is not exported (local/hidden), or no serialize
         counterpart exists, or State/BinaryReader cannot be constructed
         from the public surface. Restore-and-branch is not reachable via
         the shipped ABI; fall through to spike C.

Runs INSIDE the CABT docker image (the .so is linux/amd64 ELF).
"""

from __future__ import annotations

import ctypes
import json
import struct
import sys
from pathlib import Path


LIB = Path(
    "/usr/local/lib/python3.13/site-packages/kaggle_environments/envs/cabt/cg/libcg.so"
)

# Itanium C++ ABI mangled names we care about + the C-ish exports.
CANDIDATES = {
    "_ZN5State11deserializeER12BinaryReader": "State::deserialize(BinaryReader&)",
    "serial": "serial",
    "serialActive": "serialActive",
    "serialBench": "serialBench",
    "serialBefore": "serialBefore",
    "serialAfter": "serialAfter",
    "serialTarget": "serialTarget",
    "GetBattleData": "GetBattleData",
    "_Z16ApiGetBattleDataP7ApiData": "ApiGetBattleData(ApiData*)",
}

STB = {0: "LOCAL", 1: "GLOBAL", 2: "WEAK"}
STT = {0: "NOTYPE", 1: "OBJECT", 2: "FUNC", 3: "SECTION", 4: "FILE", 6: "TLS"}
SHN_UNDEF = 0


def parse_elf_dynsym(path: Path) -> dict:
    data = path.read_bytes()
    if data[:4] != b"\x7fELF":
        raise SystemExit("not an ELF file")
    is64 = data[4] == 2
    little = data[5] == 1
    if not is64:
        raise SystemExit("expected ELF64")
    endian = "<" if little else ">"

    e_shoff = struct.unpack_from(endian + "Q", data, 0x28)[0]
    e_shentsize = struct.unpack_from(endian + "H", data, 0x3A)[0]
    e_shnum = struct.unpack_from(endian + "H", data, 0x3C)[0]
    e_shstrndx = struct.unpack_from(endian + "H", data, 0x3E)[0]

    sections = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        name, s_type, flags, addr, offset, size, link, info, align, entsize = struct.unpack_from(
            endian + "IIQQQQIIQQ", data, off
        )
        sections.append(
            {"name_off": name, "type": s_type, "offset": offset, "size": size,
             "link": link, "entsize": entsize}
        )
    shstr = sections[e_shstrndx]
    shstrtab = data[shstr["offset"]: shstr["offset"] + shstr["size"]]

    def sec_name(s: dict) -> str:
        end = shstrtab.index(b"\x00", s["name_off"])
        return shstrtab[s["name_off"]:end].decode("latin1")

    named = {sec_name(s): s for s in sections}

    def read_symtab(sym_key: str, str_key: str) -> list[dict]:
        if sym_key not in named or str_key not in named:
            return []
        symsec = named[sym_key]
        strsec = named[str_key]
        strtab = data[strsec["offset"]: strsec["offset"] + strsec["size"]]
        entries = []
        count = symsec["size"] // 24
        for i in range(count):
            off = symsec["offset"] + i * 24
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
                endian + "IBBHQQ", data, off
            )
            end = strtab.index(b"\x00", st_name)
            name = strtab[st_name:end].decode("latin1")
            if not name:
                continue
            entries.append(
                {
                    "name": name,
                    "bind": STB.get(st_info >> 4, str(st_info >> 4)),
                    "type": STT.get(st_info & 0xF, str(st_info & 0xF)),
                    "defined": st_shndx != SHN_UNDEF,
                    "shndx": st_shndx,
                }
            )
        return entries

    return {
        "dynsym": read_symtab(".dynsym", ".dynstr"),  # what dlsym can see
        "symtab": read_symtab(".symtab", ".strtab"),  # full table if not stripped
    }


def main() -> None:
    report: dict = {"spike": "b1_serialization_feasibility", "lib": str(LIB)}
    if not LIB.exists():
        report["verdict"] = "ERROR"
        report["error"] = "libcg.so not found"
        print(json.dumps(report, indent=2))
        raise SystemExit(1)

    tables = parse_elf_dynsym(LIB)
    dynsym = {e["name"]: e for e in tables["dynsym"]}
    symtab = {e["name"]: e for e in tables["symtab"]}
    report["dynsym_count"] = len(tables["dynsym"])
    report["symtab_count"] = len(tables["symtab"])
    report["stripped_local_symtab"] = len(tables["symtab"]) == 0

    # Load via ctypes and probe dlsym resolution.
    try:
        lib = ctypes.CDLL(str(LIB))
        loaded = True
    except OSError as exc:
        lib, loaded = None, False
        report["dlopen_error"] = str(exc)

    per_symbol = {}
    for mangled, human in CANDIDATES.items():
        dyn = dynsym.get(mangled)
        full = symtab.get(mangled)
        dlsym_ok = False
        if loaded:
            try:
                dlsym_ok = bool(ctypes.cast(getattr(lib, mangled), ctypes.c_void_p).value)
            except AttributeError:
                dlsym_ok = False
        per_symbol[mangled] = {
            "human": human,
            "in_dynsym": dyn is not None,
            "dynsym_bind": dyn["bind"] if dyn else None,
            "dynsym_type": dyn["type"] if dyn else None,
            "dynsym_defined": dyn["defined"] if dyn else None,
            "in_full_symtab": full is not None,
            "dlsym_resolvable": dlsym_ok,
            # Callable = exported (global/weak), defined, and dlsym resolves it.
            "callable_via_abi": bool(
                dyn and dyn["defined"] and dyn["bind"] in ("GLOBAL", "WEAK") and dlsym_ok
            ),
        }
    report["symbols"] = per_symbol

    deser = per_symbol["_ZN5State11deserializeER12BinaryReader"]
    serialize_surface = [
        k for k, v in per_symbol.items()
        if k.startswith("serial") and v["callable_via_abi"]
    ]
    # A round-trippable pair AND a reachable buffer path (GetBattleData).
    getdata = per_symbol["GetBattleData"]["callable_via_abi"] or per_symbol[
        "_Z16ApiGetBattleDataP7ApiData"
    ]["callable_via_abi"]

    checks = {
        "deserialize_callable": deser["callable_via_abi"],
        "serialize_counterpart_callable": bool(serialize_surface),
        "buffer_path_reachable": getdata,
    }
    report["checks"] = checks
    report["serialize_surface_callable"] = serialize_surface

    if all(checks.values()):
        report["verdict"] = "GO"
        report["next"] = "spike B2: restore-and-branch validation (bit-identical replay prefixes)"
    else:
        report["verdict"] = "NO-GO"
        missing = [k for k, v in checks.items() if not v]
        report["failure"] = f"restore-and-branch not reachable via shipped ABI: {missing}"
        report["next"] = "spike C: reimplemented forward model per transition family"

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
