"""The rules a pushed improvement pass is checked against, whole, before anything is written:
the single fields (`rules.py`), and what only the pass and the bank together show (an unknown
question, a title used twice, a reference to nothing)."""

from claude_exam.api.catalogs.objectives import OBJECTIVES
from claude_exam.api.content.entity_models import EntityCatalog
from claude_exam.api.findings import rules
from claude_exam.api.findings.schemas import VaultIteration


def pass_faults(
    iteration: VaultIteration,
    stored_findings: dict[str, dict],
    stored_catalog: dict | None,
    known: set[str],
    keys: list[str],
    key_of_ref: dict[str, str],
) -> list[str]:
    """Why the pass cannot be stored (empty when it can). `known`: the ids the bank has, of
    those the pass names; `keys`: its problems' keys, and `key_of_ref` also by title."""
    faults = _question_faults(iteration, stored_findings, known) + _problem_faults(iteration, known)
    if iteration.capability_map is not None:
        faults += rules.capability_map_faults(iteration.capability_map, key_of_ref)
    catalog = iteration.entity_catalog
    if catalog is not None:
        faults += rules.entity_catalog_faults(catalog)
    if iteration.entity_links is not None:
        against = catalog or EntityCatalog.model_validate(
            {"entities": (stored_catalog or {}).get("entities") or []}
        )
        faults += rules.entity_link_faults(iteration.entity_links, against, known)
    if iteration.relations is not None:
        hub_questions = {k: set(p.question_ids) for k, p in zip(keys, iteration.problems)}
        faults += rules.relation_faults(iteration.relations, hub_questions, {o.key for o in OBJECTIVES})
    return faults


def _question_faults(iteration: VaultIteration, stored: dict[str, dict], known: set[str]) -> list[str]:
    faults: list[str] = []
    reserved = rules.reserved_titles()
    problem_titles = {p.title.lower() for p in iteration.problems}

    seen_ids: set[str] = set()
    titles: dict[str, str] = {}
    for q in iteration.questions:
        where = f"question {q.question_id}"
        if q.question_id in seen_ids:
            faults.append(f"{where}: listed twice")
        seen_ids.add(q.question_id)
        if q.question_id not in known:
            faults.append(f"{where}: the bank has no such question")
        faults += [f"{where}: title {q.title!r} {f}" for f in rules.title_faults(q.title)]
        faults += [f"{where}: {f}" for f in rules.tag_faults(q.tags)]
        low = q.title.lower()
        if low in titles:
            faults.append(f"{where}: title {q.title!r} is also question {titles[low]}'s")
        titles.setdefault(low, q.question_id)
        if low in reserved:
            faults.append(f"{where}: title {q.title!r} is the name of a wiki page")
        if low in problem_titles:
            faults.append(f"{where}: title {q.title!r} is also a problem's")
    for question_id, record in stored.items():
        low = (record.get("title") or "").lower()
        if question_id not in seen_ids and low in titles:
            faults.append(
                f"question {titles[low]}: title {record['title']!r} is stored for question {question_id}"
            )
    return faults


def _problem_faults(iteration: VaultIteration, known: set[str]) -> list[str]:
    faults: list[str] = []
    reserved = rules.reserved_titles()
    seen_titles: set[str] = set()
    seen_keys: set[str] = set()
    for p in iteration.problems:
        where = f"problem {p.title!r}"
        faults += [f"{where}: title {f}" for f in rules.title_faults(p.title)]
        if p.title.lower() in seen_titles:
            faults.append(f"{where}: title used twice")
        seen_titles.add(p.title.lower())
        if p.title.lower() in reserved:
            faults.append(f"{where}: title is the name of a wiki page")
        if p.key is not None:
            if p.key in seen_keys:
                faults.append(f"{where}: key {p.key!r} used twice")
            seen_keys.add(p.key)
        if not p.question_ids:
            faults.append(f"{where}: lists no question")
        if len(set(p.question_ids)) != len(p.question_ids):
            faults.append(f"{where}: a question is listed twice")
        faults += [f"{where}: the bank has no question {i}" for i in p.question_ids if i not in known]
        if any(not s.strip() for s in p.see):
            faults.append(f"{where}: an empty 'see' page")
    return faults
