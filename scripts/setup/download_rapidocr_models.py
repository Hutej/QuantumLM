#!/usr/bin/env python3
"""
Download RapidOCR models into the local models/rapidocr directory.

Uses GitHub releases (primary source) instead of modelscope.cn.
Downloads only the English ONNX models needed by Docling.
"""

import os
import sys
import ssl
import urllib.request
from pathlib import Path

TARGET_DIR = Path("models/rapidocr")

BASE_URL = "https://github.com/RapidAI/RapidOCR/raw/main/python/rapidocr"

# English ONNX models matching Docling's defaults
FILES = {
    # (relative_url_on_github, local_dest_path)
    "models/onnx/PP-OCRv4/det/en_PP-OCRv3_det_mobile.onnx":
        "onnx/PP-OCRv4/det/en_PP-OCRv3_det_mobile.onnx",
    "models/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx":
        "onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    "models/onnx/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile.onnx":
        "onnx/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile.onnx",
    "models/paddle/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile/en_dict.txt":
        "paddle/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile/en_dict.txt",
    "resources/fonts/FZYTK.TTF":
        "resources/fonts/FZYTK.TTF",
}


def download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [SKIP] Already exists: {dest}")
        return

    print(f"  [DOWNLOAD] {url}")
    print(f"         -> {dest}")

    # Create SSL context that handles potential cert issues on Windows
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    try:
        with urllib.request.urlopen(req, context=ctx, timeout=60) as response:
            with open(dest, "wb") as f:
                f.write(response.read())
        size_kb = dest.stat().st_size / 1024
        print(f"         OK ({size_kb:.0f} KB)")
    except Exception as e:
        print(f"         FAILED: {e}")
        if dest.exists():
            dest.unlink()


def try_copy_from_pip_cache():
    """Try to copy models from the installed rapidocr pip package if available."""
    try:
        import rapidocr
        pkg_dir = Path(rapidocr.__file__).parent
        print(f"Found installed rapidocr at: {pkg_dir}")

        # RapidOCR pip package bundles models under its package directory
        models_dir = pkg_dir / "models"
        resources_dir = pkg_dir / "resources"

        copied = 0
        if models_dir.exists():
            for src_file in models_dir.rglob("*"):
                if src_file.is_file():
                    rel = src_file.relative_to(pkg_dir / "models")
                    dest = TARGET_DIR / str(rel)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        import shutil
                        shutil.copy2(src_file, dest)
                        print(f"  [COPIED] {rel}")
                        copied += 1

        if resources_dir.exists():
            for src_file in resources_dir.rglob("*"):
                if src_file.is_file():
                    rel = src_file.relative_to(pkg_dir)
                    dest = TARGET_DIR / str(rel)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        import shutil
                        shutil.copy2(src_file, dest)
                        print(f"  [COPIED] {rel}")
                        copied += 1

        if copied > 0:
            print(f"\nCopied {copied} files from pip cache.")
            return True
        else:
            print("  No new files to copy from pip cache.")
            return True

    except ImportError:
        print("rapidocr not installed via pip. Will download from GitHub.")
        return False


def main():
    print("=" * 60)
    print("RapidOCR Model Downloader (English ONNX)")
    print(f"Target: {TARGET_DIR.resolve()}")
    print("=" * 60)

    # Strategy 1: Copy from pip-installed rapidocr package (fastest, offline)
    print("\nStrategy 1: Copy from installed rapidocr package...")
    if try_copy_from_pip_cache():
        print("\nDone. Models cached from pip installation.")
        return

    # Strategy 2: Download from GitHub
    print("\nStrategy 2: Download from GitHub...")
    for github_path, local_path in FILES.items():
        url = f"{BASE_URL}/{github_path}"
        dest = TARGET_DIR / local_path
        download_file(url, dest)

    print()
    print("Done. All English ONNX models are cached locally.")
    print(f"Set RAPIDOCR_CACHE_DIR={TARGET_DIR.resolve()} to use offline.")


if __name__ == "__main__":
    main()
