"""Keep a local, browsable view of Clip Lab uploads without copying video."""

from datetime import datetime
import os
from pathlib import Path
import re
import tempfile

from frontend.clip_score_review import paths_for


def _shortcut(index, name, folder):
    link = index / name
    if link.exists() and not link.is_symlink():
        return
    with tempfile.TemporaryDirectory(dir=index) as staging:
        staged = Path(staging) / name
        staged.symlink_to(folder.name, target_is_directory=True)
        os.replace(staged, link)


def index_upload(root, clip, *, original_name=None, completed=False):
    """Register a staged input or attach its render. Never block analysis on a shortcut."""
    if not re.fullmatch(r"upload_[0-9a-f]{24}\.(mp4|webm|mov)", clip):
        return
    index = Path(root) / "website-runs"
    try:
        source, telemetry, review, video = paths_for(root, clip)
        if index.is_symlink() or source.is_symlink():
            return
        index.mkdir(exist_ok=True)
        folder = next(index.glob(f"*__{source.stem}"), None)
        if folder is None:
            stamp = datetime.fromtimestamp(source.stat().st_mtime).strftime("%Y-%m-%d_%H-%M-%S")
            filename = Path((original_name or "").replace("\\", "/")).stem
            label = re.sub(r"[^\w-]+", "-", filename)[:40].strip("-_")
            folder = index / "__".join(filter(None, (stamp, label, source.stem)))
            folder.mkdir(exist_ok=True)
        if folder.is_symlink() or not folder.is_dir():
            return
        files = {f"input{source.suffix}": source}
        if completed:
            files.update({"output.mp4": video, "score_review.json": review, "telemetry.json": telemetry})
        for name, target in files.items():
            link = folder / name
            if target.is_file() and not target.is_symlink() and not os.path.lexists(link):
                link.symlink_to(os.path.relpath(target, folder))
        if original_name is not None:
            _shortcut(index, "latest", folder)
        if completed and (folder / "output.mp4").is_file():
            _shortcut(index, "latest-completed", folder)
    except OSError as exc:
        print(f"[Clip Lab] Could not link {clip} in {index}: {exc}")
