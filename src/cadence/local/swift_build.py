"""Compile the small Swift helpers (Apple's on-device speech) once and cache the binaries.

A helper is rebuilt only when its source changes (the cache name carries a hash of the source).
No Xcode project is involved: ``swiftc`` from the command line tools is enough.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path

SWIFT_DIR = Path(__file__).parent / "swift"
CACHE_DIR = Path.home() / "Library" / "Caches" / "cadence-voice" / "bin"


class BuildError(RuntimeError):
    pass


def helper_path(name: str) -> Path:
    """The compiled helper ``name`` (``cadence_stt`` or ``cadence_tts``), building it if needed."""
    # platform.system(), not sys.platform: mypy on Linux would call the rest unreachable
    if platform.system() != "Darwin":
        raise BuildError("the Apple speech helpers need macOS")
    source = SWIFT_DIR / f"{name}.swift"
    if not source.is_file():
        raise BuildError(f"no Swift source for {name!r}")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    binary = CACHE_DIR / f"{name}-{digest}"
    if binary.is_file():
        return binary
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sdk = subprocess.run(
        ["xcrun", "--sdk", "macosx", "--show-sdk-path"], capture_output=True, text=True, check=False
    ).stdout.strip()
    command = ["swiftc", "-O", "-parse-as-library"] if name == "cadence_stt" else ["swiftc", "-O"]
    if sdk:
        command += ["-sdk", sdk]
    temporary = binary.with_suffix(".partial")
    result = subprocess.run(
        [*command, str(source), "-o", str(temporary)], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise BuildError(f"swiftc failed for {name}: {result.stderr.strip()[-600:]}")
    temporary.rename(binary)
    return binary
