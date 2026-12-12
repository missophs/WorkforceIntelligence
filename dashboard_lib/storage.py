"""Saving the people file in the cloud — private storage.

Melissa, Dec 11, 2026: "I can't have when they close the
session that's it. We need to find a way to save it." The
saved file lives in a private cloud space under her account,
separate from the public code repository: a private GitHub
repository, read and written through GitHub's API with a key
(token) that lives only in the app's settings (Streamlit
secrets). Nothing is stored on anyone's computer; invited
people sign in and their numbers are where they left them.

What is saved: one saved file for each year (Melissa,
Dec 11, 2026, simpler design; Dec 12: saving the same
year again replaces that year's saved file). The staff list itself
carries a Quarter column (Q1, Q2, Q3, Q4) and the app
works the quarters out itself from it when someone picks
what to look at. The
most recently saved year's file is what loads on sign-in
for everyone invited. A saved year can be deleted from
the Saved files controls (Melissa, Dec 12, 2026: "how do
we delete a year if we want to?") — only saved years,
never the built-in numbers. Index
entries written by the earlier design (main / quarter /
trial saves) are still read gracefully — they list under
their year like any saved file — but nothing new is saved
that way.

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

# The only kind of save now: one file for one year.
# Earlier kinds ("main", "quarter", "trial") may still sit
# in an existing index; they are read, never written.
SNAPSHOT_KINDS = ("year",)
LEGACY_KINDS = ("main", "quarter", "trial")

SAVING_LINE = (
    "After you drop a file in, save it right below with "
    "“Save this year’s file.” You do not have to drop a "
    "file in every time. There is one saved file for "
    "each year, and the quarters are part of that saved "
    "file. Save the same year again whenever the file "
    "changes — the newer file replaces the older one. "
    "Once a year’s file is saved, it is saved in the "
    "cloud, privately, and it loads when you sign in — "
    "for everyone invited. Then pick the year you want "
    "to look at on the left-hand side. Nothing is "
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

    def delete(self, path: str) -> None:
        self.files.pop(path, None)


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


    def delete(self, path: str) -> None:
        # Deleting needs the file's current version marker;
        # a path that is already gone is not an error.
        existing = self._request("GET", path)
        if not existing or not existing.get("sha"):
            return
        self._request("DELETE", path, {
            "message": f"Delete {path}",
            "sha": existing["sha"],
            "branch": self._branch,
        })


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
    """What a saved file is called on the page, in plain
    words: "2025 file". Legacy entries keep a readable
    label from whatever they carry."""
    year = snapshot.get("year")
    if year:
        return f"{year} file"
    if snapshot.get("label"):
        return str(snapshot["label"])
    return "Saved file"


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
                  kind: str = "year", year: int | None = None,
                  saved_by: str = "",
                  today: str | None = None) -> dict:
    """Save one year's people file. The original file is
    stored as it arrived, plus one
    line in the index saying which year it belongs to, when
    it was saved and who saved it. Saving the same year
    again replaces that year's saved file: the older
    save for the year is removed, so there is always
    one saved file for each year."""
    if kind not in SNAPSHOT_KINDS:
        raise StorageError(
            "only a year's file can be saved")
    if not year:
        raise StorageError("a saved file needs its year")
    saved_date = today or date.today().isoformat()
    digest = hashlib.sha256(data).hexdigest()[:10]
    name_bit = f"{year}-file"
    snapshot_id = f"{saved_date}-{name_bit}-{digest}"
    suffix = ".xlsx" if (filename or "").lower().endswith(
        ".xlsx") or data[:2] == b"PK" else ".csv"
    path = f"{SNAPSHOT_DIR}/{snapshot_id}{suffix}"
    index = read_index(backend)
    replaced = [s for s in index
                if _entry_year(s) == int(year)]
    backend.write(path, data)
    snapshot = {
        "id": snapshot_id,
        "kind": kind,
        "year": int(year) if year else None,
        "quarter": None,
        "label": "",
        "filename": str(filename or f"people-file{suffix}"),
        "path": path,
        "saved_date": saved_date,
        "saved_by": str(saved_by or ""),
    }
    for old in replaced:
        old_path = str(old.get("path") or "")
        if old_path and old_path != path:
            backend.delete(old_path)
    index = [s for s in index
             if _entry_year(s) != int(year)]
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
    """The saved file that loads on sign-in: the most
    recently saved year's file. Legacy entries are read
    gracefully — the newest non-trial entry wins, and a
    lone legacy trial entry still loads rather than
    stranding the reader."""
    if not index:
        return None
    mains = [s for s in index if s.get("kind") != "trial"]
    return mains[-1] if mains else index[-1]


def snapshots_by_year(index: list[dict]) -> dict[int, list[dict]]:
    """Saved files by year, newest year first — one entry
    per saved year, the newest save of that year. Legacy
    entries group under their year (or their saved date's
    year) the same way; the picker shows one file per
    year so it stays readable."""
    newest: dict[int, dict] = {}
    for snap in index:
        year = snap.get("year")
        if not year:
            try:
                year = int(str(snap.get("saved_date"))[:4])
            except (TypeError, ValueError):
                continue
        newest[int(year)] = snap
    return {year: [newest[year]]
            for year in sorted(newest, reverse=True)}


def _entry_year(snapshot: dict) -> int | None:
    year = snapshot.get("year")
    if year:
        try:
            return int(year)
        except (TypeError, ValueError):
            return None
    try:
        return int(str(snapshot.get("saved_date"))[:4])
    except (TypeError, ValueError):
        return None


def delete_year(backend, year: int) -> int:
    """Delete one saved year (Melissa, Dec 12, 2026).

    Every save belonging to that year is removed — its
    file in the private space and its line in the list —
    so the year no longer loads for anyone. Other saved
    years are untouched, and the built-in numbers are
    never in storage, so they cannot be deleted. Returns
    how many saves were removed; deleting a year that is
    not saved removes nothing."""
    year = int(year)
    index = read_index(backend)
    keep = [s for s in index if _entry_year(s) != year]
    removed = [s for s in index if _entry_year(s) == year]
    if not removed:
        return 0
    for snap in removed:
        path = str(snap.get("path") or "")
        if path:
            backend.delete(path)
    backend.write(
        INDEX_PATH,
        json.dumps(keep, indent=2).encode("utf-8"))
    return len(removed)


def previous_quarter(year: int, quarter: int) -> tuple[int, int]:
    """The quarter before this one, across the year line:
    the quarter before 2026 quarter 1 is 2025 quarter 4."""
    if quarter > 1:
        return year, quarter - 1
    return year - 1, 4
