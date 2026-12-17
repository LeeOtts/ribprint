"""Tell the user when a newer ribprint is out.

One plain GET to GitHub's public list of ribprint releases, at most once per run,
in the background. Nothing about the computer, the scan or the user is sent (no
version number, no ID; only a generic "ribprint" User-Agent, which GitHub requires).
Any problem (offline, slow, rate-limited, odd reply) means no notice and no error.
Users can turn it off in the About box ("update_check": "off" in settings.json),
and RIBPRINT_NO_UPDATE_CHECK=1 turns it off too (used by tests and CI).

What counts as a newer version:
- numbered releases (tags like v0.3.18), prereleases included, because every
  ribprint release so far is marked as a test build;
- the "latest-build" release that the README's download links point to. Its
  version is read from its title, "Latest test build (0.3.20)".
Drafts and anything without a clear version number are ignored. The link always
goes to a release page that this code builds itself, never to a URL from the reply.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

from .. import __version__

REPO = "LeeOtts/ribprint"
API_URL = f"https://api.github.com/repos/{REPO}/releases?per_page=30"
PAGE_URL = f"https://github.com/{REPO}/releases/tag/"
TIMEOUT_S = 6

_TAG = re.compile(r"^v(\d+(?:\.\d+){1,3})$")
_BUILD_TITLE = re.compile(r"\((\d+(?:\.\d+){1,3})\)")


def parse_version(text: str):
    """'0.3.20' -> (0, 3, 20); None if it isn't a plain dotted version."""
    if not isinstance(text, str) or not re.fullmatch(r"\d+(?:\.\d+){1,3}", text):
        return None
    t = tuple(int(p) for p in text.split("."))
    return t + (0,) * (4 - len(t))


def newest_release(releases) -> tuple[str, str] | None:
    """From GitHub's release list, the newest (version, tag) or None."""
    best = None
    if not isinstance(releases, list):
        return None
    for r in releases:
        if not isinstance(r, dict) or r.get("draft"):
            continue
        tag = r.get("tag_name")
        if not isinstance(tag, str):
            continue
        ver = None
        m = _TAG.match(tag)
        if m:
            ver = m.group(1)
        elif tag == "latest-build":
            m = _BUILD_TITLE.search(str(r.get("name") or ""))
            ver = m.group(1) if m else None
        if ver is None or parse_version(ver) is None:
            continue
        if best is None or parse_version(ver) > parse_version(best[0]):
            best = (ver, tag)
    return best


def compare(releases, current: str = __version__) -> dict:
    """What the page needs: {"newer": bool, "version", "url"} (url only when newer)."""
    found = newest_release(releases)
    cur = parse_version(current)
    if not found or cur is None or parse_version(found[0]) <= cur:
        return {"newer": False, "current": current}
    ver, tag = found
    return {"newer": True, "current": current, "version": ver, "url": PAGE_URL + tag}


def fetch_releases(timeout: float = TIMEOUT_S):
    req = urllib.request.Request(API_URL, headers={
        "User-Agent": "ribprint", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if r.status != 200:
            return None
        return json.loads(r.read(2_000_000))


def check(enabled: bool) -> dict:
    """Never raises. {"newer": False} on any problem or when turned off."""
    if not enabled or os.environ.get("RIBPRINT_NO_UPDATE_CHECK"):
        return {"newer": False, "current": __version__, "off": True}
    try:
        return compare(fetch_releases())
    except Exception:
        return {"newer": False, "current": __version__}
