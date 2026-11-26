"""Atomic whole-database reset for the primary/replica pair.

The previous implementation deleted the two SQLite files one after another
with plain ``os.remove``. A storage error on the replica file therefore left
the system split: the primary was already gone while the replica still held
the old data, and the error surfaced as an unhandled 500. Concurrent requests
landing in the middle of the deletion could additionally observe the *new*
primary together with the *old* replica, so reconciling batch 1 produced
bogus status mismatches.

This module fixes both problems:

* :class:`ResetGate` is an in-process writer-preferring reader/writer gate.
  Ordinary write / advance / reconcile requests take the *shared* side and
  still run in parallel; a reset takes the *exclusive* side, so every request
  observes either the pre-reset pair of databases or the post-reset pair,
  never a mixture.
* :func:`reset_databases` never mutates a live database in place. A fresh
  database is fully built in a side file, then swapped into place with
  ``os.rename`` (atomic on the same filesystem). The old files are only removed
  after every swap succeeded and the new databases proved writable. Any
  storage error at any point restores every affected database to its exact
  previous contents: waybills, logs and replication progress are all retained.
"""

from __future__ import annotations

import os
import threading
import uuid
from contextlib import contextmanager

from .db import connect, init_primary, init_replica, utc_now

# SQLite sidecar files that can sit next to the main database file.
_SIDECARS = ("", "-wal", "-shm")
_RESET_MARKERS = (".reset-tmp-", ".reset-old-", ".reset-keep-")


class ResetGate:
    """Writer-preferring reader/writer gate for the single-process server.

    Shared holders (normal requests) may overlap with each other. An exclusive
    holder (a reset) waits for all shared holders to leave and, while waiting,
    blocks *new* shared holders so a stream of ordinary traffic cannot starve
    the reset ("writer preference").
    """

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.RLock())
        self._readers = 0
        self._writer_active = False
        self._writers_waiting = 0

    @contextmanager
    def shared(self):
        with self._cond:
            while self._writer_active or self._writers_waiting:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def exclusive(self):
        with self._cond:
            self._writers_waiting += 1
            try:
                while self._writer_active or self._readers > 0:
                    self._cond.wait()
                self._writer_active = True
            finally:
                self._writers_waiting -= 1
        try:
            yield
        finally:
            with self._cond:
                self._writer_active = False
                self._cond.notify_all()


# --------------------------------------------------------------------------
# File-level helpers
# --------------------------------------------------------------------------

def _family(path: str) -> list[str]:
    """All SQLite files currently present for ``path`` (main + WAL/SHM)."""
    found = [path] if os.path.exists(path) else []
    for suffix in ("-wal", "-shm"):
        side = path + suffix
        if os.path.exists(side):
            found.append(side)
    return found


def _remove(path: str) -> None:
    """Remove a single file, letting ``OSError`` propagate to the caller."""
    os.remove(path)


def _checkpoint(path: str) -> None:
    """Flush WAL content into the main file so a rename carries everything."""
    conn = connect(path)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


def _cleanup_residue(path: str) -> None:
    """Remove leftover side files from an earlier crashed reset attempt."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    base = os.path.basename(path)
    for name in os.listdir(directory):
        if name.startswith(tuple(base + marker for marker in _RESET_MARKERS)):
            _remove(os.path.join(directory, name))


def _build_fresh(path: str, tmp_path: str, kind: str) -> None:
    """Create a fully initialised empty database in a side file.

    No row is ever inserted here: even a deleted row would leave a footprint
    in ``sqlite_sequence`` (AUTOINCREMENT), making post-reset commit numbers
    start above 1. Schema creation alone materialises a writable database; a
    real write probe runs later via :func:`_assert_writable` against the
    swapped database and is rolled back so the sequence stays untouched.
    """
    conn = connect(tmp_path)
    try:
        if kind == "primary":
            init_primary(conn)
            tables = {
                r["name"]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            assert {"commits", "change_log", "waybills"} <= tables
        else:
            init_replica(conn)
            row = conn.execute(
                "SELECT applied_commit, applied_seq FROM replica_state WHERE id = 1"
            ).fetchone()
            if row is None or int(row["applied_commit"]) != 0:
                raise RuntimeError("新建备库的复制进度未正确归零。")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    for suffix in ("-wal", "-shm"):
        side = tmp_path + suffix
        if os.path.exists(side):
            _remove(side)


def _swap_into_place(path: str, tmp_path: str, old_paths: list[str], token: str) -> None:
    """Atomically move the fresh database into ``path``; self-restore on error.

    Renames within one directory are atomic on POSIX, so an observer (blocked
    by :class:`ResetGate` anyway) only ever sees old or new, never a partial
    file. On failure the on-disk layout is restored to exactly what it was
    before the call and the ``OSError`` is re-raised.
    """
    moved_aside: list[tuple[str, str]] = []
    fresh_installed = False
    try:
        for live in old_paths:
            kept = f"{live}.reset-old-{token}"
            os.rename(live, kept)
            moved_aside.append((live, kept))
        os.rename(tmp_path, path)
        fresh_installed = True
    except OSError:
        if fresh_installed:
            # Every old file was parked successfully; undo in reverse order.
            try:
                os.rename(path, tmp_path)
            except OSError:
                pass
            for live, kept in reversed(moved_aside):
                if not os.path.exists(live) and os.path.exists(kept):
                    try:
                        os.rename(kept, live)
                    except OSError:
                        pass
        else:
            # The fresh file never took the live name. Only the old files that
            # were actually moved need restoring; a live file whose first
            # rename failed is still under its original name and must not be
            # touched.
            for live, kept in reversed(moved_aside):
                if not os.path.exists(live) and os.path.exists(kept):
                    try:
                        os.rename(kept, live)
                    except OSError:
                        pass
        raise


def _assert_writable(path: str, kind: str) -> None:
    """Prove the swapped database still accepts writes, leaving no footprint.

    The probe transaction is always rolled back: a committed-then-deleted row
    would still bump the AUTOINCREMENT sequence and break "numbering from 1".
    A rolled-back write exercises the same storage/journal path while leaving
    ``sqlite_sequence`` and every table untouched.
    """
    conn = connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        if kind == "primary":
            conn.execute(
                "INSERT INTO commits (created_at, note) VALUES (?, '')",
                (utc_now(),),
            )
        else:
            conn.execute(
                "UPDATE replica_state SET updated_at = ? WHERE id = 1",
                (utc_now(),),
            )
        conn.execute("ROLLBACK")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        conn.close()


# --------------------------------------------------------------------------
# Cross-database orchestration
# --------------------------------------------------------------------------

def reset_databases(primary_path: str, replica_path: str) -> None:
    """Reset both databases together, atomically across storage failures.

    On success both databases are empty: new primary commits number from 1
    (fresh AUTOINCREMENT sequence) and replica progress is 0. On *any*
    ``OSError`` every affected database is restored to its previous state and
    the error is re-raised so the caller can report failure to the operator.

    The caller must hold :meth:`ResetGate.exclusive`.
    """
    targets = [(primary_path, "primary"), (replica_path, "replica")]
    token = uuid.uuid4().hex[:12]
    # Only swaps that fully landed (fresh file live, old files parked aside)
    # are recorded. A swap that failed already restored itself in place.
    installed: list[tuple[str, list[str]]] = []

    try:
        for path, kind in targets:
            old_paths = _prepare(path, kind, token)
            installed.append((path, old_paths))
        # Both swaps landed: prove the new databases are genuinely writable
        # before any old data is destroyed.
        for path, kind in targets:
            _assert_writable(path, kind)
    except Exception:
        _restore_installed(installed, token)
        _sweep_targets([p for p, _ in targets], token)
        raise

    # Success: retire the retained old files. A failure here means the reset
    # cannot be fully committed, so roll everything back rather than leave the
    # operator with a half-promised result.
    try:
        for path, _kind in targets:
            for kept in _abandoned_files(path, token):
                _remove(kept)
    except OSError:
        _restore_installed(installed, token)
        _sweep_targets([p for p, _ in targets], token)
        raise


def reset_single_database(path: str, kind: str) -> None:
    """Reset one database (the standalone "reset replica" action).

    Same build/swap/verify/retire protocol as :func:`reset_databases`, so a
    storage failure restores the database's previous waybills, log and
    progress instead of silently losing them.
    """
    token = uuid.uuid4().hex[:12]
    installed: list[tuple[str, list[str]]] = []
    try:
        old_paths = _prepare(path, kind, token)
        installed.append((path, old_paths))
        _assert_writable(path, kind)
        for kept in _abandoned_files(path, token):
            _remove(kept)
    except Exception:
        _restore_installed(installed, token)
        _sweep_targets([path], token)
        raise


def _prepare(path: str, kind: str, token: str) -> list[str]:
    """Checkpoint, build the fresh database and swap it into place.

    Returns the previous live files (now parked under ``.reset-old-*`` names).
    Raises with the previous layout already restored on any failure.
    """
    _cleanup_residue(path)
    _checkpoint(path)
    old_paths = _family(path)
    tmp_path = f"{path}.reset-tmp-{token}"
    _build_fresh(path, tmp_path, kind)
    _swap_into_place(path, tmp_path, old_paths, token)
    return old_paths


def _restore_installed(installed: list[tuple[str, list[str]]], token: str) -> None:
    """Put every successfully swapped database back to its old contents."""
    for path, old_paths in reversed(installed):
        # The fresh database currently owns the live name; park it, then
        # return each old file (main + sidecars) to its canonical name.
        if os.path.exists(path):
            try:
                os.rename(path, f"{path}.reset-keep-{token}")
            except OSError:
                pass
        for live in old_paths:
            kept = f"{live}.reset-old-{token}"
            if not os.path.exists(live) and os.path.exists(kept):
                try:
                    os.rename(kept, live)
                except OSError:
                    pass


def _sweep_targets(paths: list[str], token: str) -> None:
    """Best-effort removal of every marker file left by this attempt.

    Live database names are never touched, so a self-restored swap whose old
    files were never moved keeps its data intact.
    """
    for path in paths:
        for marked in _token_files(path, token):
            try:
                _remove(marked)
            except OSError:
                pass


def _token_files(path: str, token: str) -> list[str]:
    """Marker side files of one reset attempt, identified by token.

    Only ``*.reset-tmp-*`` / ``*.reset-keep-*`` / ``*.reset-old-*`` names are
    returned. The live database name itself is never a marker: when an early
    rename failed the old file may still sit under that name and must be
    preserved rather than swept away.
    """
    patterns: list[str] = [
        f"{path}.reset-tmp-{token}",
        f"{path}.reset-keep-{token}",
    ]
    for suffix in _SIDECARS:
        patterns.append(f"{path}{suffix}.reset-old-{token}")
        patterns.append(f"{path}{suffix}.reset-keep-{token}")
        patterns.append(f"{path}{suffix}.reset-tmp-{token}")
    return [p for p in patterns if os.path.exists(p)]


def _abandoned_files(path: str, token: str) -> list[str]:
    """Old files retained for a successful swap, ready to be retired."""
    found: list[str] = []
    for suffix in _SIDECARS:
        kept = f"{path}{suffix}.reset-old-{token}"
        if os.path.exists(kept):
            found.append(kept)
    return found
