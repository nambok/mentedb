"""Things to do later and corrections through the Python SDK.

Requires the native extension (``maturin develop``); skipped without it.
"""

import pytest

mentedb = pytest.importorskip("mentedb._mentedb_python")


def test_something_to_do_later_until_it_is_done(tmp_path):
    from mentedb import MenteDB

    db = MenteDB(str(tmp_path / "db"))
    todo = db.store("Renew the domain", memory_type="semantic", due=1_000_000,
                    expires=4_000_000_000_000_000)
    assert db.intentions()[0]["intention"]["state"] == "waiting"
    shown = db.recall_for_injection("lunch", query_embedding=[0.1] * 384)
    assert (shown[0]["id"], shown[0]["reason"]) == (todo, "due")
    assert db.recall_for_injection("lunch", query_embedding=[0.1] * 384,
                                   exclude_ids=[todo]) == []

    with pytest.raises(ValueError):
        db.change_intention(todo, "moved")
    assert db.change_intention(todo, "done")["state"] == "done"
    assert db.intentions() == []
    assert len(db.intentions(closed=True)) == 1
    told = db.corrections({todo: shown[0]["version"]})
    assert told[0]["change"] == "edited"
    assert db.corrections({todo: told[0]["version"]}) == []
    db.close()
