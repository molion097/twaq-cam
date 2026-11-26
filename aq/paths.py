"""The only place that knows where data and results live.

DATA    = $AQ_DATA    or <repo>/data     the dataset root (the Zenodo record unpacked; in the lab a symlink)
RESULTS = $AQ_RESULTS or <repo>/results  runs, baselines, logs, queue state, phone outputs

Relative AQ_DATA/AQ_RESULTS values are made absolute (queue workers and their jobs run in different directories).
Paths inside manifests are relative to DATA (e.g. frames/2024/037/037_20240101_0700.jpg).
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data(*parts: str) -> str:
    return os.path.join(os.path.abspath(os.environ.get("AQ_DATA") or os.path.join(REPO, "data")), *parts)


def results(*parts: str) -> str:
    return os.path.join(os.path.abspath(os.environ.get("AQ_RESULTS") or os.path.join(REPO, "results")), *parts)


def code_version() -> str:
    """Git commit of the code that is running (with '+dirty' if the working tree differs), or 'unknown' outside git.
    Recorded in every run's config so the code behind each result can be checked."""
    import subprocess
    try:
        c = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        d = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--", "aq"], capture_output=True, text=True,
                           timeout=10)
        return c.stdout.strip() + ("+dirty" if d.stdout.strip() else "") if c.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# dataset layout (relative to DATA)
MANIFEST = {"2024": os.path.join("manifests", "frames_2024.csv"),
            "2025_26": os.path.join("manifests", "frames_2025_26.csv")}
FRAMES = "frames"          # frames/<tag>/<station>/<name>.jpg
SPLITS = "splits"          # splits/<scheme>.csv
CACHE = "cache"            # cache/frames<size>_<tag>.npy, dct_<tag>.npy, frames_<tag>.json
MOENV = "moenv"            # moenv/hourly_<site>.csv
CODIS = os.path.join("weather", "codis")  # weather/codis/<CWA station>/<element>_<YYYY-MM>.csv
