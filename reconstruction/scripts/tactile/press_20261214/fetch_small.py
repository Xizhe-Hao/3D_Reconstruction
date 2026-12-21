"""Copy everything except the depth/colour images of every session to a local folder.

  python fetch_small.py --src <.../Data/1215 on the Drive mount> --dst <local folder>
Reads loose session folders (share_press_20261215/sessions/<name>/) and store-only zips
(press_20261214_four_d405_zips/sessions/<name>.zip) without downloading the zips whole.
"""
import os, sys, glob, shutil, zipfile
def arg(n, d=None): return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
SRC, DST = arg("--src"), os.path.abspath(arg("--dst"))
Z = os.path.join(SRC, "press_20261214_four_d405_zips"); LOOSE = os.path.join(SRC, "share_press_20261215")
skip = lambda p: "/depth/" in p or "/color/" in p
os.makedirs(DST + "/sessions", exist_ok=True)
for f in ("README.md", "sessions.csv", "WHERE_IS_WHAT.txt"): shutil.copy(os.path.join(Z, f), DST)
for d in ("calibration", "code"): shutil.copytree(os.path.join(Z, d), os.path.join(DST, d), dirs_exist_ok=True)
for zf in sorted(glob.glob(Z + "/sessions/*.zip")):
    z = zipfile.ZipFile(zf); n = 0
    for i in z.infolist():
        if i.is_dir() or skip(i.filename): continue
        out = os.path.join(DST, "sessions", i.filename)
        if os.path.isfile(out) and os.path.getsize(out) == i.file_size: continue
        os.makedirs(os.path.dirname(out), exist_ok=True); open(out, "wb").write(z.read(i)); n += 1
    print("zip  ", os.path.basename(zf), n, flush=True)
for sd in sorted(glob.glob(LOOSE + "/sessions/*/")):
    s = os.path.basename(sd.rstrip("/")); n = 0
    if os.path.isfile(os.path.join(Z, "sessions", s + ".zip")): continue
    for root, dirs, files in os.walk(sd):
        dirs[:] = [d for d in dirs if d not in ("depth", "color")]
        for f in files:
            src = os.path.join(root, f); out = os.path.join(DST, "sessions", s, os.path.relpath(src, sd))
            if os.path.isfile(out) and os.path.getsize(out) == os.path.getsize(src): continue
            os.makedirs(os.path.dirname(out), exist_ok=True); shutil.copy(src, out); n += 1
    print("loose", s, n, flush=True)
