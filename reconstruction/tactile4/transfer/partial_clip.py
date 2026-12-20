"""Extract only complete CRC-verified frames from the growing stored camera ZIP."""

import argparse
import binascii
import struct
import zipfile
from pathlib import Path

from sample_drive import pack


def select(src, wanted):
    records = {}
    while len(head := src.read(30)) == 30:
        h = struct.unpack("<IHHHHHIIIHH", head)
        if h[0] != 0x04034B50:
            break
        if h[2] & 9:
            raise ValueError("Encrypted or streamed entry")
        name = src.read(h[9]).decode()
        src.seek(h[10], 1)
        if name not in wanted:
            src.seek(h[7], 1)
            continue
        if h[3] != 0 or h[7] != h[8] or not (0 < h[7] <= 3 * 1024**2):
            raise ValueError("Invalid frame")
        data = src.read(h[7])
        if len(data) != h[7]:
            break
        if binascii.crc32(data) != h[6]:
            raise ValueError("CRC failure")
        records[name] = data
        if len(records) == len(wanted):
            return records
    raise EOFError("Clip incomplete")


def extract(root, name, center, serial):
    cam = name + "/d405_" + serial + "/"
    key = f"video/{name}__{serial}__color.zip"
    if (root / key).exists():
        return
    (partial,) = (root / "sessions").glob("." + name + ".zip.*.part")
    with partial.open("rb") as src:
        sel = select(
            src, {cam + f"color/{k:09d}.jpg" for k in range(center - 30, center + 83)}
        )
    with zipfile.ZipFile(root / "samples" / (name + ".zip")) as z:
        for k in ["frames.csv", "d455.json"]:
            sel[cam + k] = z.read(cam + k)
    pack(root, key, sel)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    for name, center in [("B_A1_r2-right", 1567), ("B_A1_r4c3-single", 1604)]:
        for calib in sorted((args.root / "calibration").glob("d405_world_*.json")):
            try:
                extract(args.root, name, center, calib.stem.split("_")[-1])
            except (EOFError, FileNotFoundError):
                break
