"""Versioned review protocol, freezing for formal review, deviations, and query building.

Exploration mode: protocol can change freely; searches are still logged.
Formal mode: a frozen protocol version is required before any search runs, and any
later change creates a new version plus a recorded deviation (PRISMA 2020 item 24c).
"""

from __future__ import annotations

import re
from typing import Any

from .db import Store, now
from .models import Mode, Protocol


class ProtocolError(RuntimeError):
    pass


def save_protocol(store: Store, protocol: Protocol, note: str | None = None) -> int:
    """Store a new protocol version. If the latest version is frozen, a deviation reason is required."""
    latest = latest_version(store)
    version = 1 if latest is None else latest["version"] + 1
    if latest and latest["frozen"] and not note:
        raise ProtocolError(
            "the current protocol is frozen; saving a new version is a deviation and needs a reason (note)"
        )
    store.insert("protocol_version", version=version, content=protocol.model_dump(), note=note)
    if latest and latest["frozen"]:
        store.insert("deviation", protocol_version=version,
                     description=_diff_summary(Protocol(**latest["content"]), protocol), reason=note)
    store.audit("protocol.save", "protocol_version", version, note=note)
    return version


def freeze(store: Store, registration: str | None = None) -> int:
    latest = latest_version(store)
    if latest is None:
        raise ProtocolError("no protocol to freeze")
    if latest["frozen"]:
        return int(latest["version"])
    content = dict(latest["content"])
    if registration:
        content["registration"] = registration
    store.execute("UPDATE protocol_version SET frozen=1, frozen_at=?, content=? WHERE id=?",
                  (now(), content, latest["id"]))
    store.audit("protocol.freeze", "protocol_version", latest["version"], registration=registration)
    return int(latest["version"])


def latest_version(store: Store) -> dict[str, Any] | None:
    return store.one("SELECT * FROM protocol_version ORDER BY version DESC LIMIT 1")


def current_protocol(store: Store) -> Protocol:
    latest = latest_version(store)
    if latest is None:
        raise ProtocolError("no protocol saved yet: run `slr protocol set` first")
    return Protocol(**latest["content"])


def require_search_allowed(store: Store) -> int:
    """Return the protocol version a search runs under. Formal mode needs a frozen protocol."""
    proj = store.project()
    latest = latest_version(store)
    if latest is None:
        raise ProtocolError("no protocol saved yet")
    if proj and proj["mode"] == Mode.FORMAL.value and not latest["frozen"]:
        raise ProtocolError("formal review: freeze the protocol before running searches (`slr protocol freeze`)")
    return int(latest["version"])


def _diff_summary(old: Protocol, new: Protocol) -> str:
    a, b = old.model_dump(), new.model_dump()
    changed = [k for k in b if a.get(k) != b.get(k)]
    return "changed fields: " + (", ".join(changed) if changed else "none")


# ---------------------------------------------------------------- query building

def _quote(term: str) -> str:
    term = term.strip()
    return f'"{term}"' if re.search(r"\s|-", term) else term


def boolean_query(blocks: list[list[str]]) -> str:
    """Concept blocks -> `(a OR "b c") AND (d OR e)`. Exactly what gets logged and sent."""
    parts = []
    for block in blocks:
        terms = [_quote(t) for t in block if t.strip()]
        if not terms:
            continue
        parts.append(terms[0] if len(terms) == 1 else "(" + " OR ".join(terms) + ")")
    if not parts:
        raise ProtocolError("search_terms is empty: add at least one concept block")
    return " AND ".join(parts)


def arxiv_query(blocks: list[list[str]]) -> str:
    """arXiv API syntax: all:"a b" OR all:c, AND between blocks."""
    parts = []
    for block in blocks:
        terms = [f'all:"{t.strip()}"' if " " in t.strip() else f"all:{t.strip()}" for t in block if t.strip()]
        if terms:
            parts.append("(" + " OR ".join(terms) + ")" if len(terms) > 1 else terms[0])
    if not parts:
        raise ProtocolError("search_terms is empty")
    return " AND ".join(parts)


def keywords(protocol: Protocol) -> list[str]:
    """Flat lower-case keyword list for ranking and screening suggestions."""
    out: list[str] = []
    for block in protocol.search_terms:
        for t in block:
            t = t.strip().lower()
            if t and t not in out:
                out.append(t)
    return out


def split_blocks(blocks: list[list[str]], render, limit: int) -> list[list[list[str]]]:  # type: ignore[no-untyped-def]
    """Split a long query into sub-queries whose URL-encoded length fits `limit`.

    The largest block is halved until every part fits. The union of the parts' results equals the
    results of the full query (OR distributes over AND), so recall is unchanged.
    """
    from urllib.parse import quote

    def fits(bs: list[list[str]]) -> bool:
        return len(quote(render(bs))) <= limit

    todo, done = [blocks], []
    while todo:
        bs = todo.pop()
        if fits(bs):
            done.append(bs)
            continue
        i = max(range(len(bs)), key=lambda k: len(bs[k]))
        if len(bs[i]) < 2:
            raise ProtocolError("a single combination of terms is longer than the source allows; shorten the terms")
        half = len(bs[i]) // 2
        todo.append([*bs[:i], bs[i][half:], *bs[i + 1:]])
        todo.append([*bs[:i], bs[i][:half], *bs[i + 1:]])
    return done
