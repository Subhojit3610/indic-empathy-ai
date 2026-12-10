"""Lightweight standard-library helpers for reading Linux container and process memory."""

from __future__ import annotations

from pathlib import Path

_PROC_STATUS_PATH = Path("/proc/self/status")
_CGROUP_V2_MEM_PATH = Path("/sys/fs/cgroup/memory.current")
_CGROUP_V1_MEM_PATH = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")


def parse_proc_status_mb(text: str, field: str) -> float | None:
    """Parse a `/proc/self/status` memory field (kB) and return MiB rounded to 1 decimal."""
    prefix = f"{field}:"
    for line in text.splitlines():
        if line.startswith(prefix):
            parts = line[len(prefix) :].split()
            if parts:
                try:
                    kb = int(parts[0])
                except ValueError:
                    return None
                return round(kb / 1024.0, 1)
    return None


def read_cgroup_memory_mb(
    v2_path: Path = _CGROUP_V2_MEM_PATH,
    v1_path: Path = _CGROUP_V1_MEM_PATH,
) -> float | None:
    """Read cgroup v2 or v1 memory usage in bytes and return MiB rounded to 1 decimal."""
    for path in (v2_path, v1_path):
        try:
            raw = path.read_text(encoding="utf-8").strip()
            raw_bytes = int(raw)
        except (OSError, ValueError):
            continue
        return round(raw_bytes / (1024.0 * 1024.0), 1)
    return None


def read_memory_stats(
    proc_status_path: Path = _PROC_STATUS_PATH,
    cgroup_v2_path: Path = _CGROUP_V2_MEM_PATH,
    cgroup_v1_path: Path = _CGROUP_V1_MEM_PATH,
) -> dict[str, float | None]:
    """Return process RSS, peak RSS, and container memory in MiB (`None` off Linux)."""
    proc_text = ""
    try:
        proc_text = proc_status_path.read_text(encoding="utf-8")
    except OSError:
        proc_text = ""

    return {
        "memory_rss_mb": parse_proc_status_mb(proc_text, "VmRSS") if proc_text else None,
        "memory_peak_mb": parse_proc_status_mb(proc_text, "VmHWM") if proc_text else None,
        "container_memory_mb": read_cgroup_memory_mb(
            v2_path=cgroup_v2_path,
            v1_path=cgroup_v1_path,
        ),
    }
