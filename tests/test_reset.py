"""Tests for the atomic primary+replica reset and its concurrency gate."""

import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import core  # noqa: E402
from app.db import connect, init_primary, init_replica  # noqa: E402
from app.resetting import ResetGate, reset_databases, reset_single_database  # noqa: E402


@pytest.fixture()
def populated(tmp_path):
    primary_path = str(tmp_path / "primary.db")
    replica_path = str(tmp_path / "replica.db")
    primary = connect(primary_path)
    replica = connect(replica_path)
    init_primary(primary)
    init_replica(replica)
    core.create_commit(
        primary,
        [
            core.Change("WB1", "upsert", "已揽收", "上海"),
            core.Change("WB2", "upsert", "运输中", "北京"),
        ],
        note="第一批",
    )
    core.create_commit(primary, [core.Change("WB3", "upsert", "派送中", "广州")], note="第二批")
    core.advance_one(primary, replica, {})
    primary.close()
    replica.close()
    return primary_path, replica_path


def _snapshot_primary(path):
    conn = connect(path)
    rows = conn.execute(
        "SELECT commit_no, waybill_no, op, status FROM change_log ORDER BY seq"
    ).fetchall()
    head = core.primary_head(conn)
    live = core.live_count(conn)
    conn.close()
    return [tuple(r) for r in rows], head, live


def _snapshot_replica(path):
    conn = connect(path)
    rows = conn.execute(
        "SELECT commit_no, waybill_no, op, status FROM apply_log ORDER BY seq"
    ).fetchall()
    pos = core.replica_position(conn)
    live = core.live_count(conn)
    conn.close()
    return [tuple(r) for r in rows], pos, live


def _no_reset_residue(path):
    directory = os.path.dirname(os.path.abspath(path))
    base = os.path.basename(path)
    leftovers = [
        name
        for name in os.listdir(directory)
        if ".reset-tmp-" in name or ".reset-old-" in name or ".reset-keep-" in name
        or name.startswith(base + ".reset")
    ]
    return leftovers == []


# --------------------------------------------------------------------------
# Successful resets
# --------------------------------------------------------------------------

def test_reset_all_makes_both_databases_empty(populated):
    primary_path, replica_path = populated
    reset_databases(primary_path, replica_path)

    p_conn = connect(primary_path)
    r_conn = connect(replica_path)
    try:
        assert core.primary_head(p_conn) == 0
        assert p_conn.execute("SELECT COUNT(*) c FROM change_log").fetchone()["c"] == 0
        assert core.live_count(p_conn) == 0
        pos = core.replica_position(r_conn)
        assert pos["applied_commit"] == 0
        assert pos["applied_seq"] == 0
        assert r_conn.execute("SELECT COUNT(*) c FROM apply_log").fetchone()["c"] == 0
        assert core.live_count(r_conn) == 0
    finally:
        p_conn.close()
        r_conn.close()

    assert _no_reset_residue(primary_path)
    assert _no_reset_residue(replica_path)


def test_primary_renumbers_from_batch_one_after_reset(populated):
    primary_path, replica_path = populated
    reset_databases(primary_path, replica_path)
    conn = connect(primary_path)
    try:
        commit_no = core.create_commit(conn, [core.Change("WB9", "upsert", "已揽收")])
        assert commit_no == 1
        assert core.primary_head(conn) == 1
    finally:
        conn.close()


def test_reset_single_replica_keeps_primary_intact(populated):
    primary_path, replica_path = populated
    before_primary = _snapshot_primary(primary_path)
    reset_single_database(replica_path, "replica")

    assert _snapshot_primary(primary_path) == before_primary
    r_conn = connect(replica_path)
    try:
        pos = core.replica_position(r_conn)
        assert pos["applied_commit"] == 0 and pos["applied_seq"] == 0
        assert r_conn.execute("SELECT COUNT(*) c FROM apply_log").fetchone()["c"] == 0
    finally:
        r_conn.close()
    assert _no_reset_residue(replica_path)


def test_replica_can_reapply_from_batch_one_after_reset(populated):
    primary_path, replica_path = populated
    reset_single_database(replica_path, "replica")
    primary = connect(primary_path)
    replica = connect(replica_path)
    try:
        result = core.advance_one(primary, replica, {})
        assert result.applied and result.commit_no == 1
        assert core.replica_position(replica)["applied_commit"] == 1
    finally:
        primary.close()
        replica.close()


# --------------------------------------------------------------------------
# Storage failure -> full rollback
# --------------------------------------------------------------------------

def test_storage_error_on_replica_restores_both_databases(monkeypatch, populated):
    primary_path, replica_path = populated
    before_primary = _snapshot_primary(primary_path)
    before_replica = _snapshot_replica(replica_path)

    real_rename = os.rename

    def fail_replica_rename(src, dst):
        if str(src).startswith(replica_path):
            raise OSError("simulated storage failure on replica")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", fail_replica_rename)
    with pytest.raises(OSError):
        reset_databases(primary_path, replica_path)

    assert _snapshot_primary(primary_path) == before_primary
    assert _snapshot_replica(replica_path) == before_replica
    assert _no_reset_residue(primary_path)
    assert _no_reset_residue(replica_path)


def test_storage_error_while_retiring_backups_rolls_back(monkeypatch, populated):
    primary_path, replica_path = populated
    before_primary = _snapshot_primary(primary_path)
    before_replica = _snapshot_replica(replica_path)

    real_remove = os.remove

    def fail_old_file_removal(path):
        if ".reset-old-" in str(path):
            raise OSError("simulated failure deleting backup")
        return real_remove(path)

    monkeypatch.setattr(os, "remove", fail_old_file_removal)
    with pytest.raises(OSError):
        reset_databases(primary_path, replica_path)

    assert _snapshot_primary(primary_path) == before_primary
    assert _snapshot_replica(replica_path) == before_replica
    assert _no_reset_residue(primary_path)
    assert _no_reset_residue(replica_path)


def test_storage_error_during_single_replica_reset_restores_it(monkeypatch, populated):
    _primary_path, replica_path = populated
    before_replica = _snapshot_replica(replica_path)

    real_rename = os.rename

    def fail_replica_rename(src, dst):
        if str(src) == replica_path and ".reset-old-" in str(dst):
            raise OSError("simulated storage failure")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", fail_replica_rename)
    with pytest.raises(OSError):
        reset_single_database(replica_path, "replica")

    assert _snapshot_replica(replica_path) == before_replica
    assert _no_reset_residue(replica_path)


def test_wal_content_survives_a_failed_reset(monkeypatch, populated):
    primary_path, replica_path = populated
    # Force uncommitted-to-main WAL state by leaving recent writes checkpointed
    # only inside WAL; the reset must checkpoint before swapping and, on
    # failure, restore data readable through a brand-new connection.
    conn = connect(primary_path)
    core.create_commit(conn, [core.Change("WB4", "upsert", "已签收")])
    conn.close()
    before_primary = _snapshot_primary(primary_path)

    real_rename = os.rename

    def fail_replica_rename(src, dst):
        if str(src).startswith(replica_path):
            raise OSError("boom")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", fail_replica_rename)
    with pytest.raises(OSError):
        reset_databases(primary_path, replica_path)

    assert _snapshot_primary(primary_path) == before_primary


# --------------------------------------------------------------------------
# ResetGate semantics
# --------------------------------------------------------------------------

def test_gate_allows_parallel_shared_holders():
    gate = ResetGate()
    inside = threading.Event()
    released = threading.Event()

    def holder():
        with gate.shared():
            inside.set()
            released.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    assert inside.wait(2)
    # A second shared holder does not block while the first is still inside.
    with gate.shared():
        pass
    released.set()
    t.join(2)
    assert not t.is_alive()


def test_gate_exclusive_waits_for_shared_then_blocks_new_ones():
    gate = ResetGate()
    shared_entered = threading.Event()
    release_shared = threading.Event()
    exclusive_acquired = threading.Event()
    writer_done = threading.Event()
    new_reader_blocked = threading.Event()
    new_reader_ran = threading.Event()

    def first_reader():
        with gate.shared():
            shared_entered.set()
            release_shared.wait(5)

    t1 = threading.Thread(target=first_reader)
    t1.start()
    assert shared_entered.wait(2)

    def writer():
        with gate.exclusive():
            exclusive_acquired.set()
            time.sleep(0.15)
        writer_done.set()

    t2 = threading.Thread(target=writer)
    t2.start()
    time.sleep(0.1)
    assert not exclusive_acquired.is_set()  # waiting on the reader

    def late_reader():
        new_reader_blocked.set()
        with gate.shared():
            new_reader_ran.set()

    t3 = threading.Thread(target=late_reader)
    t3.start()
    assert new_reader_blocked.wait(2)
    time.sleep(0.1)
    assert not new_reader_ran.is_set()  # writer preference: queued behind reset

    release_shared.set()
    assert exclusive_acquired.wait(2)
    assert not new_reader_ran.is_set()  # still blocked while reset runs
    assert writer_done.wait(2)
    assert new_reader_ran.wait(2)
    for t in (t1, t2, t3):
        t.join(2)
        assert not t.is_alive()


# --------------------------------------------------------------------------
# HTTP-level behaviour through the Flask app
# --------------------------------------------------------------------------

@pytest.fixture()
def http_app(tmp_path):
    from app import create_app

    application = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test",
            "PRIMARY_DB": str(tmp_path / "primary.db"),
            "REPLICA_DB": str(tmp_path / "replica.db"),
            "DROP_RULES": "",
            "AUTO_SEED": False,
            "FAULTS": None,
        }
    )
    return application


@pytest.fixture()
def client(http_app):
    return http_app.test_client()


def _seed_via_http(client):
    client.post("/primary/bulk")
    client.post("/replica/advance", data={"steps": "5"})


def test_reset_all_endpoint_clears_and_renumbers(client, http_app):
    _seed_via_http(client)
    resp = client.post("/admin/reset-all", follow_redirects=True)
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "清空" in body and "第 1 批" in body

    page = client.get("/").get_data(as_text=True)
    assert "#0" in page  # head back to zero
    assert "已应用" not in page or "#0" in page

    resp = client.post(
        "/primary/commit",
        data={"waybill_no": "WB2001", "status": "已揽收", "consignee": "", "note": ""},
        follow_redirects=False,
    )
    assert resp.status_code == 302
    page = client.get("/").get_data(as_text=True)
    assert "#1" in page  # fresh numbering starts at one


def test_reset_all_endpoint_reports_failure_and_keeps_data(monkeypatch, client, http_app):
    _seed_via_http(client)
    primary_path = http_app.config["PRIMARY_DB"]
    replica_path = http_app.config["REPLICA_DB"]

    from app import core as core_mod

    p_before = connect(primary_path)
    head_before = core_mod.primary_head(p_before)
    p_before.close()
    r_before = connect(replica_path)
    pos_before = core_mod.replica_position(r_before)
    r_before.close()

    real_rename = os.rename

    def fail_replica(src, dst):
        if str(src).startswith(replica_path):
            raise OSError("simulated disk error")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", fail_replica)
    resp = client.post("/admin/reset-all", follow_redirects=True)
    body = resp.get_data(as_text=True)
    assert "清空失败" in body
    assert "已保留" in body

    p_after = connect(primary_path)
    assert core_mod.primary_head(p_after) == head_before
    p_after.close()
    r_after = connect(replica_path)
    assert core_mod.replica_position(r_after)["applied_commit"] == pos_before["applied_commit"]
    r_after.close()
    assert _no_reset_residue(primary_path)
    assert _no_reset_residue(replica_path)


def test_requests_during_reset_never_see_mixed_databases(http_app):
    client = http_app.test_client()
    _seed_via_http(client)
    gate = http_app.extensions["reset_gate"]
    reset_started = threading.Event()
    release_reset = threading.Event()

    # Pause the reset after the gate is acquired but before any file work.
    original_exclusive = gate.exclusive

    def paused_exclusive():
        ctx = original_exclusive()

        class Wrapped:
            def __enter__(self):
                ctx.__enter__()
                reset_started.set()
                release_reset.wait(5)
                return ctx

            def __exit__(self, *exc):
                return ctx.__exit__(*exc)

        return Wrapped()

    gate.exclusive = paused_exclusive

    def do_reset():
        client.post("/admin/reset-all")

    t = threading.Thread(target=do_reset)
    t.start()
    assert reset_started.wait(2)

    # A write and a reconcile landing while the reset holds the gate must wait
    # rather than read a half-reset pair.
    write_done = threading.Event()
    write_seen = {}

    def do_write():
        resp = client.post(
            "/primary/commit",
            data={"waybill_no": "WB3001", "status": "已揽收", "consignee": "", "note": ""},
        )
        write_seen["status"] = resp.status_code
        write_done.set()

    tw = threading.Thread(target=do_write)
    tw.start()
    time.sleep(0.2)
    assert not write_done.is_set()

    reconcile_done = threading.Event()
    reconcile_body = {}

    def do_reconcile():
        resp = client.get("/reconcile?commit=1&lo=WB1&hi=WB9999")
        reconcile_body["text"] = resp.get_data(as_text=True)
        reconcile_done.set()

    tr = threading.Thread(target=do_reconcile)
    tr.start()
    time.sleep(0.2)
    assert not reconcile_done.is_set()  # blocked, never judged mixed databases

    release_reset.set()
    assert write_done.wait(3)
    assert reconcile_done.wait(3)
    assert write_seen["status"] == 302
    # After the reset the old commits are gone; the queued write is commit #1
    # of the *new* primary, so no bogus mismatch against an old replica exists.
    page = client.get("/").get_data(as_text=True)
    assert "#1" in page
    assert "状态不符" not in reconcile_body["text"]
    t.join(2)
    tw.join(2)
    tr.join(2)


def test_replica_reset_endpoint_failure_is_reported(monkeypatch, client, http_app):
    _seed_via_http(client)
    replica_path = http_app.config["REPLICA_DB"]
    r_before = connect(replica_path)
    from app import core as core_mod
    pos_before = core_mod.replica_position(r_before)
    r_before.close()

    real_rename = os.rename

    def fail_replica(src, dst):
        if str(src) == replica_path and ".reset-old-" in str(dst):
            raise OSError("disk full")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", fail_replica)
    resp = client.post("/replica/reset", follow_redirects=True)
    assert "重置备库失败" in resp.get_data(as_text=True)

    r_after = connect(replica_path)
    assert core_mod.replica_position(r_after)["applied_commit"] == pos_before["applied_commit"]
    r_after.close()
    assert _no_reset_residue(replica_path)
