"""Memories of different agents and users stay apart through the Python SDK.

Requires the native extension (``maturin develop``); skipped without it.
"""

import pytest

mentedb = pytest.importorskip("mentedb._mentedb_python")

NOBODY = "00000000-0000-0000-0000-000000000000"
AGENT = "00000000-0000-0000-0000-000000000001"
ANN = "00000000-0000-0000-0000-0000000000a1"
BOB = "00000000-0000-0000-0000-0000000000a2"


def test_each_user_sees_their_own_and_what_is_shared(tmp_path):
    from mentedb import MenteDB

    db = MenteDB(str(tmp_path / "db"))
    shared = db.store("The office opens at nine")
    ann = db.store("The locker code of Ann is 1111", agent_id=AGENT, user_id=ANN)
    bob = db.store("The locker code of Bob is 2222", agent_id=AGENT, user_id=BOB)

    owners = {i: (m["agent_id"], m["user_id"])
              for i in (shared, ann, bob) for m in [db.get_memory(i)]}
    assert owners == {shared: (NOBODY, NOBODY), ann: (AGENT, ANN), bob: (AGENT, BOB)}

    hits = db.search_hybrid("locker code office", agent_id=AGENT, user_id=ANN)
    assert {h.id for h in hits} == {shared, ann}
    mql = "RECALL memories LIMIT 10"
    assert db.recall(mql, agent_id=AGENT, user_id=ANN).memory_count == 2
    assert db.recall(mql).memory_count == 3
    db.close()
