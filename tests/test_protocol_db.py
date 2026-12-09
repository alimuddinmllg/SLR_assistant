import pytest

from slr_assistant.db import Store
from slr_assistant.models import Protocol
from slr_assistant.protocol import (
    ProtocolError,
    arxiv_query,
    boolean_query,
    current_protocol,
    freeze,
    keywords,
    require_search_allowed,
    save_protocol,
)

from conftest import PROTOCOL


def test_init_twice_fails(store):
    with pytest.raises(RuntimeError):
        store.init_project("again")


def test_protocol_versions_and_freeze_requires_deviation_reason(store):
    assert require_search_allowed(store) == 1
    v = freeze(store, registration="https://osf.io/abcd")
    assert v == 1
    assert current_protocol(store).registration == "https://osf.io/abcd"
    changed = Protocol(**{**PROTOCOL, "year_from": 2020})
    with pytest.raises(ProtocolError):
        save_protocol(store, changed)
    v2 = save_protocol(store, changed, note="widened date range after pilot")
    assert v2 == 2
    dev = store.query("SELECT * FROM deviation")
    assert len(dev) == 1 and "year_from" in dev[0]["description"] and "pilot" in dev[0]["reason"]
    actions = [a["action"] for a in store.query("SELECT action FROM audit_log")]
    assert "protocol.freeze" in actions and actions.count("protocol.save") == 2


def test_formal_mode_requires_frozen_protocol(store):
    store.set_mode("formal")
    with pytest.raises(ProtocolError, match="freeze"):
        require_search_allowed(store)
    freeze(store)
    assert require_search_allowed(store) == 1


def test_protocol_validation():
    with pytest.raises(ValueError):
        Protocol(title="x", research_questions=["  "])


def test_query_builders():
    blocks = [["prompt injection", "jailbreak"], ["PDF"], ["detection", "anti-spam"]]
    assert boolean_query(blocks) == '("prompt injection" OR jailbreak) AND PDF AND (detection OR "anti-spam")'
    assert arxiv_query(blocks) == '(all:"prompt injection" OR all:jailbreak) AND all:PDF AND (all:detection OR all:anti-spam)'
    with pytest.raises(ProtocolError):
        boolean_query([[" "]])


def test_keywords_dedup():
    p = Protocol(**{**PROTOCOL, "search_terms": [["PDF", "pdf"], ["Detection"]]})
    assert keywords(p) == ["pdf", "detection"]


def test_store_json_roundtrip_and_newer_schema(tmp_path):
    s = Store(tmp_path / "x.sqlite")
    rid = s.insert("study", label="s")
    eid = s.insert("evidence", study_id=rid, kind="fact", field="f", conditions={"a": [1, 2]}, extractor="t")
    assert s.get("evidence", eid)["conditions"] == {"a": [1, 2]}
    s.execute("UPDATE meta SET value='99' WHERE key='schema_version'")
    s.close()
    with pytest.raises(RuntimeError, match="newer"):
        Store(tmp_path / "x.sqlite")
