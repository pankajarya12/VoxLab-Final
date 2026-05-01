"""Verify Python + system dependencies for VoxLab."""
from __future__ import annotations
import importlib, shutil, sys

REQUIRED = [
    "streamlit", "numpy", "pandas", "sklearn", "librosa",
    "soundfile", "matplotlib", "plotly", "joblib", "scipy",
]
OPTIONAL = ["sounddevice"]
SYS_BINS = {"ffmpeg": "MP3/M4A decoding"}
SYS_LIBS_HINT = {
    "libportaudio": "Microphone recording (apt install libportaudio2)",
}

GREEN, YELLOW, RED, NC = "\033[0;32m", "\033[1;33m", "\033[0;31m", "\033[0m"


def check_module(name: str, optional: bool = False) -> bool:
    try:
        importlib.import_module(name)
        print(f"  {GREEN}✓{NC} {name}")
        return True
    except Exception as e:
        tag = f"{YELLOW}!{NC}" if optional else f"{RED}✗{NC}"
        print(f"  {tag} {name}  ({e.__class__.__name__})")
        return optional


def check_binary(name: str, why: str) -> bool:
    if shutil.which(name):
        print(f"  {GREEN}✓{NC} {name}  — {why}")
        return True
    print(f"  {YELLOW}!{NC} {name} not found — {why}")
    return False


def main() -> int:
    print("Python packages (required):")
    ok = all(check_module(m) for m in REQUIRED)
    print("\nPython packages (optional):")
    for m in OPTIONAL:
        check_module(m, optional=True)
    print("\nSystem binaries:")
    for b, why in SYS_BINS.items():
        check_binary(b, why)
    print("\nHints:")
    for lib, hint in SYS_LIBS_HINT.items():
        print(f"  • {lib}: {hint}")
    print()
    if not ok:
        print(f"{RED}Missing required packages — run: pip install -r requirements.txt{NC}")
        return 1
    print(f"{GREEN}All required dependencies present.{NC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
