"""Find videos and figures worth sharing in Slack."""

from pathlib import Path

MEDIA_SUFFIXES = (".mp4", ".png", ".gif", ".jpg", ".jpeg")
SLACK_FILE_LIMIT_BYTES = 900 * 1024 * 1024


def is_media(path):
    return Path(path).suffix.lower() in MEDIA_SUFFIXES


def new_media(root, since, limit=6, max_bytes=SLACK_FILE_LIMIT_BYTES):
    """Return media files under root modified after `since`, newest first, skipping .git."""
    root = Path(root)
    found = []
    for path in root.rglob("*"):
        if ".git" in path.relative_to(root).parts or not path.is_file() or not is_media(path):
            continue
        stat = path.stat()
        if stat.st_mtime > since and stat.st_size <= max_bytes:
            found.append((stat.st_mtime, path))
    found.sort(reverse=True)
    return [path for _, path in found[:limit]]


def committed_media(root, changed_paths, limit=6, max_bytes=SLACK_FILE_LIMIT_BYTES):
    """Return media files among the paths a branch changed, in the order given."""
    root = Path(root)
    files = [root / path for path in changed_paths if is_media(path)]
    files = [path for path in files if path.is_file() and path.stat().st_size <= max_bytes]
    return files[:limit]
