"""Build the midterm submission zip from git-tracked files only.

Usage (from the repo root):
    python scripts/make_submission.py --group 3 --title "PhanLoaiCamXucTinTaiChinh" \
        --leader "Nguyen Van A" --student-id 3124123456 --extra D:/nop_bai --dry-run

Output name follows the course rule: Nhom??_TenDeTai_HoTen_MaSV.zip (HoTen_MaSV = group leader).
Only tracked files are packed, so `.env`, `data/raw/`, checkpoints and ONNX files can never
enter the zip. Files from `--extra` (report PDF, slides, poster, video link) are copied under
`nop_bai/` in the zip because they are not kept in git.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import unicodedata
import zipfile
from pathlib import Path

# Never packed, even if someone force-added them to git.
FORBIDDEN_PREFIXES = ("data/raw/", "data/cache/", "checkpoints/", ".claude/", "wandb/")
FORBIDDEN_NAMES = {".env", "CLAUDE.local.md"}
FORBIDDEN_SUFFIXES = (".pt", ".bin", ".safetensors", ".onnx", ".parquet")
MAX_FILE_MB = 25  # a single tracked file above this is probably data or a model


def ascii_word(text: str) -> str:
    """Turn 'Nguyễn Văn A' into 'NguyenVanA': drop accents, spaces and symbols."""
    text = text.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return "".join(w[:1].upper() + w[1:] for w in re.findall(r"[A-Za-z0-9]+", text))


def zip_name(group: int, title: str, leader: str, student_id: str) -> str:
    """Return `Nhom03_TenDeTai_HoTen_MaSV.zip`; raises ValueError on a bad MSSV or empty part."""
    if not re.fullmatch(r"\d{6,12}", student_id):
        raise ValueError(f"student id must be 6-12 digits, got {student_id!r}")
    parts = [f"Nhom{group:02d}", ascii_word(title), ascii_word(leader), student_id]
    if not all(parts):
        raise ValueError("title and leader must contain letters or digits")
    return "_".join(parts) + ".zip"


def is_forbidden(path: str) -> bool:
    """True when a repo-relative path must not go into the zip."""
    p = path.replace("\\", "/")
    return (
        p.startswith(FORBIDDEN_PREFIXES)
        or p.rsplit("/", 1)[-1] in FORBIDDEN_NAMES
        or p.endswith(FORBIDDEN_SUFFIXES)
    )


def select_files(tracked: list[str]) -> tuple[list[str], list[str]]:
    """Split tracked paths into (kept, refused)."""
    kept = [p for p in tracked if not is_forbidden(p)]
    refused = [p for p in tracked if is_forbidden(p)]
    return kept, refused


def tracked_files(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True
    ).stdout.decode("utf-8")
    return [p for p in out.split("\0") if p]


def build(root: Path, out: Path, extra: Path | None, dry_run: bool) -> int:
    kept, refused = select_files(tracked_files(root))
    # `.claude/` is shared tooling config: left out quietly, not an error.
    refused_quiet = [p for p in refused if p.startswith(".claude/")]
    refused = [p for p in refused if p not in refused_quiet]
    for p in refused:
        print(f"REFUSED (tracked but must not be shared): {p}")
    big = [p for p in kept if (root / p).stat().st_size > MAX_FILE_MB * 1024 * 1024]
    for p in big:
        print(f"WARNING: larger than {MAX_FILE_MB} MB, share by link instead: {p}")
    extra_files = sorted(f for f in extra.rglob("*") if f.is_file()) if extra else []
    total = sum((root / p).stat().st_size for p in kept) + sum(f.stat().st_size for f in extra_files)
    print(f"{len(kept)} repo files + {len(extra_files)} extra files, {total / 1e6:.1f} MB uncompressed")
    if dry_run:
        print(f"dry run: would write {out}")
        return 1 if refused or big else 0
    top = out.stem
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in kept:
            z.write(root / p, f"{top}/{p}")
        for f in extra_files:
            z.write(f, f"{top}/nop_bai/{f.relative_to(extra).as_posix()}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 1 if refused or big else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--group", type=int, required=True)
    ap.add_argument("--title", required=True, help="project name; accents and spaces are removed")
    ap.add_argument("--leader", required=True, help="group leader full name")
    ap.add_argument("--student-id", required=True, help="group leader MSSV")
    ap.add_argument("--extra", type=Path, help="folder with report PDF, slides, poster (not in git)")
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    name = zip_name(a.group, a.title, a.leader, a.student_id)
    root = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], check=True,
                               capture_output=True, text=True).stdout.strip())
    return build(root, a.out_dir / name, a.extra, a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
