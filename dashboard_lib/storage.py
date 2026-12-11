"""Saving the people file in the cloud — private storage.

Melissa, Dec 11, 2026: "I can't have when they close the
session that's it. We need to find a way to save it." The
saved file lives in a private cloud space under her account,
separate from the public code repository: a private GitHub
repository, read and written through GitHub's API with a key
(token) that lives only in the app's settings (Streamlit
secrets). Nothing is stored on anyone's computer; invited
people sign in and their numbers are where they left them.

What is saved: snapshots. An uploaded file can be saved as
the main file, as a quarter (a year and Q1–Q4), as a whole
year, or as a trial copy with its own name to play with.
The most recent main/quarter/year snapshot is what loads on
sign-in; a trial copy never replaces it unless someone saves
it as the main file on purpose. There is no delete anywhere
(Melissa: saved quarters stay, so a quarter can be looked
back at). Saved quarters group by year — 2025 with its four
quarters, 2026 with its four — pick the year, then the
quarter or the whole year.

If the settings carry no storage key (local tests, the live
app before setup), :func:`storage_backend` returns ``None``
and the app behaves exactly as it did before saving existed:
an uploaded file works for that visit, and the saving
controls explain plainly that saving is not switched on yet.
No errors, no red boxes. The key is never hardcoded, never
logged, and never shown.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import urllib.error
import urllib.request
from datetime import date

# The settings (Streamlit secrets) that switch saving on.
# Melissa pastes exactly this shape, with her own key:
#
#     [storage]
#     token = "paste-your-key-here"
#     repo = "missophs/workforce-intelligence-saved-files"
#
# ``branch`` is optional and defaults to "main".
SECRETS_SECTION = "storage"
INDEX_PATH = "index.json"
SNAPSHOT_DIR = "snapshots"

# Snapshot kinds. "main", "quarter" and "year" snapshots are
# the shared record — the most recent of them is what loads
# on sign-in. A "trial" copy is for playing with and never
# becomes the loaded file on its own.
SNAPSHOT_KINDS = ("main", "quarter", "year", "trial")
MAIN_KINDS = ("main", "quarter", "year")

SAVING_LINE = (
    "Your file is saved in the cloud, privately — sign in "
    "and your numbers are where you left them. Nothing is "
    "stored on your computer."
)
SAVING_OFF_LINE = (
    "Saving is not switched on yet, so a file you drop in "
    "works for this visit only. Once saving is switched on, "
    "your file is saved in the cloud, privately — sign in "
    "and your numbers are where you left them, and nothing "
    "is stored on your computer."
)


class StorageError(RuntimeError):
    """A save/load against the private space failed. The UI
    turns this into one plain sentence — never a red box,
    never the key, never a raw error."""


# ---------------------------------------------------------------------------
# Backends: one tiny interface — read a path, write a path.
# The GitHub backend talks to the private repository; the
# memory backend is the fake the tests save and load against.
# ---------------------------------------------------------------------------

class MemoryBackend:
    """In-memory storage with the GitHub backend's shape.

    Used by the tests (and only the tests): save, list and
    load run the exact same code paths as the real backend,
    against a dict instead of the cloud.
    """

    def __init__(self):
        self.files: dict[str, bytes] = {}

    def read(self, path: str) -> bytes | None:
        return self.files.get(path)

    def write(self, path: str, data: bytes) -> None:
        self.files[path] = bytes(data)


class GitHubBackend:
    """The private repository, through GitHub's contents API.

    Only the standard library is used, so no new package is
    needed. The key travels in the request header only; it
    is never written to a file, a log, or the page.
    """

    def __init__(self, token: str, repo: str,
                 branch: str = "main"):
        self._token = token
        self._repo = repo.strip().strip("/")
        self._branch = branch or "main"

    def _request(self, method: str, path: str,
                 payload: dict | None = None) -> dict | None:
        url = (f"https://api.github.com/repos/{self._repo}"
               f"/contents/{path}")
        if method == "GET":
            url += f"?ref={self._branch}"
        body = (json.dumps(payload).encode("utf-8")
                if payload is not None else None)
        request = urllib.request.Request(
            url, data=body, method=method,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": "workforce-intelligence-app",
            })
        try:
            with urllib.request.urlopen(request,
                                        timeout=30) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and method == "GET":
                return None
            raise StorageError(
                f"storage request failed ({exc.code})") from None
        except Exception:
            raise StorageError("storage request failed") from None
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            raise StorageError("storage reply unreadable") from None

    def read(self, path: str) -> bytes | None:
        reply = self._request("GET", path)
        if reply is None:
            return None
        encoded = reply.get("content") or ""
        try:
            return base64.b64decode(encoded)
        except Exception:
            raise StorageError("saved file unreadable") from None

    def write(self, path: str, data: bytes) -> None:
        # Replacing a file needs its current version marker;
        # a brand-new path has none. Either way the write is
        # one commit in the private repository.
        existing = self._request("GET", path)
        payload = {
            "message": f"Save {path}",
            "content": base64.b64encode(data).decode("ascii"),
            "branch": self._branch,
        }
        if existing and existing.get("sha"):
            payload["sha"] = existing["sha"]
        self._request("PUT", path, payload)


def storage_backend(secrets) -> GitHubBackend | None:
    """The storage backend from the app's settings, or None.

    ``secrets`` is anything mapping-like (``st.secrets`` in
    the app, a plain dict in tests). Saving is on only when
    the ``[storage]`` section carries both a key and the
    private repository's name; anything missing or unreadable
    means off, and the app carries on exactly as before.
    """
    try:
        section = secrets[SECRETS_SECTION]
        token = str(section["token"]).strip()
        repo = str(section["repo"]).strip()
        branch = str(section.get("branch", "main")).strip()
    except Exception:
        return None
    if not token or "/" not in repo:
        return None
    return GitHubBackend(token, repo, branch or "main")


# ---------------------------------------------------------------------------
# Snapshots: the index, saving, loading, grouping, comparisons
# ---------------------------------------------------------------------------

def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-",
                  str(text).strip().lower()).strip("-")
    return slug or "copy"


def snapshot_label(snapshot: dict) -> str:
    """What a saved snapshot is called on the page, in plain
    words: "2025, quarter 3", "2025, whole year", "Main
    file", or the trial copy's own name."""
    kind = snapshot.get("kind")
    year = snapshot.get("year")
    quarter = snapshot.get("quarter")
    if kind == "quarter" and year and quarter:
        return f"{year}, quarter {quarter}"
    if kind == "year" and year:
        return f"{year}, whole year"
    if kind == "trial":
        return str(snapshot.get("label") or "Trial copy")
    return "Main file"


def read_index(backend) -> list[dict]:
    """The saved snapshots, oldest first. No index yet (the
    private space is new) reads as no snapshots, not an
    error."""
    raw = backend.read(INDEX_PATH)
    if not raw:
        return []
    try:
        index = json.loads(raw.decode("utf-8"))
    except Exception:
        raise StorageError("saved list unreadable") from None
    if not isinstance(index, list):
        return []
    return [s for s in index if isinstance(s, dict)]


def save_snapshot(backend, data: bytes, filename: str | None,
                  kind: str, year: int | None = None,
                  quarter: int | None = None,
                  label: str = "", saved_by: str = "",
                  today: str | None = None) -> dict:
    """Save an uploaded file's bytes as a snapshot.

    The original file is stored as it arrived, plus one line
    in the index saying what it is (main / quarter / year /
    trial copy), which year and quarter it belongs to, when
    it was saved and who saved it. Saving the same quarter
    again adds a newer snapshot for that quarter; nothing is
    ever deleted, so every saved quarter stays look-back-able.
    """
    if kind not in SNAPSHOT_KINDS:
        raise StorageError(f"unknown snapshot kind {kind!r}")
    if kind == "quarter" and not (year and quarter in (1, 2, 3, 4)):
        raise StorageError("a quarter needs its year and quarter")
    if kind == "year" and not year:
        raise StorageError("a whole-year save needs its year")
    saved_date = today or date.today().isoformat()
    digest = hashlib.sha256(data).hexdigest()[:10]
    name_bit = _slug(label) if kind == "trial" else kind
    if kind == "quarter":
        name_bit = f"{year}-q{quarter}"
    elif kind == "year":
        name_bit = f"{year}-whole-year"
    snapshot_id = f"{saved_date}-{name_bit}-{digest}"
    suffix = ".xlsx" if (filename or "").lower().endswith(
        ".xlsx") or data[:2] == b"PK" else ".csv"
    path = f"{SNAPSHOT_DIR}/{snapshot_id}{suffix}"
    backend.write(path, data)
    snapshot = {
        "id": snapshot_id,
        "kind": kind,
        "year": int(year) if year else None,
        "quarter": int(quarter) if quarter else None,
        "label": str(label or "").strip(),
        "filename": str(filename or f"people-file{suffix}"),
        "path": path,
        "saved_date": saved_date,
        "saved_by": str(saved_by or ""),
    }
    index = read_index(backend)
    index.append(snapshot)
    backend.write(
        INDEX_PATH,
        json.dumps(index, indent=2).encode("utf-8"))
    return snapshot


def load_snapshot(backend, snapshot: dict) -> bytes:
    """A saved snapshot's file bytes, as they were uploaded."""
    data = backend.read(str(snapshot.get("path") or ""))
    if data is None:
        raise StorageError("saved file not found")
    return data


def main_snapshot(index: list[dict]) -> dict | None:
    """The snapshot that loads on sign-in: the most recently
    saved main / quarter / year snapshot. Trial copies never
    become the loaded file on their own."""
    mains = [s for s in index if s.get("kind") in MAIN_KINDS]
    return mains[-1] if mains else None


def snapshots_by_year(index: list[dict]) -> dict[int, list[dict]]:
    """Saved snapshots grouped by year, newest year first —
    2026 with its four quarters, 2025 with its four. Within
    a year: quarters in order, then the whole year, then
    trial copies; only the newest save of each quarter /
    whole year is offered (older saves stay in the private
    space, undeleted, but the picker shows one entry per
    quarter so it stays readable). Trial copies and main
    saves with no year group under their saved date's year.
    """
    newest: dict[tuple, dict] = {}
    others: list[dict] = []
    for snap in index:
        kind = snap.get("kind")
        if kind in ("quarter", "year"):
            newest[(kind, snap.get("year"),
                    snap.get("quarter"))] = snap
        else:
            others.append(snap)
    grouped: dict[int, list[dict]] = {}
    for snap in list(newest.values()) + others:
        year = snap.get("year")
        if not year:
            try:
                year = int(str(snap.get("saved_date"))[:4])
            except (TypeError, ValueError):
                continue
        grouped.setdefault(int(year), []).append(snap)

    def _order(snap: dict):
        kind = snap.get("kind")
        if kind == "quarter":
            return (0, int(snap.get("quarter") or 0))
        if kind == "year":
            return (1, 0)
        if kind == "main":
            return (2, 0)
        return (3, 0)

    for year in grouped:
        grouped[year].sort(key=_order)
    return dict(sorted(grouped.items(), reverse=True))


def quarter_snapshot(index: list[dict], year: int,
                     quarter: int) -> dict | None:
    """The newest saved snapshot for one quarter, or None."""
    found = None
    for snap in index:
        if (snap.get("kind") == "quarter"
                and snap.get("year") == year
                and snap.get("quarter") == quarter):
            found = snap
    return found


def previous_quarter(year: int, quarter: int) -> tuple[int, int]:
    """The quarter before this one, across the year line:
    the quarter before 2026 quarter 1 is 2025 quarter 4."""
    if quarter > 1:
        return year, quarter - 1
    return year - 1, 4


def comparison_snapshots(index: list[dict], snapshot: dict
                         ) -> list[tuple[str, dict]]:
    """What a picked quarter compares against, when those
    snapshots exist: the previous quarter (across the year
    line) and the same quarter last year. Missing snapshots
    simply do not appear — nothing is invented."""
    if snapshot.get("kind") != "quarter":
        return []
    year = int(snapshot["year"])
    quarter = int(snapshot["quarter"])
    out = []
    prev_year, prev_q = previous_quarter(year, quarter)
    prev = quarter_snapshot(index, prev_year, prev_q)
    if prev is not None:
        out.append((f"the previous quarter "
                    f"({prev_year}, quarter {prev_q})", prev))
    same = quarter_snapshot(index, year - 1, quarter)
    if same is not None:
        out.append((f"the same quarter last year "
                    f"({year - 1}, quarter {quarter})", same))
    return out
