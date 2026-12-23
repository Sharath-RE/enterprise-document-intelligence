"""Evaluate retrieval against the actual chunks of each selected source PDF."""
from hashlib import sha256
from pathlib import Path

import torch

from backend.app.ingestion.document import ingest_pdf
from backend.app.review import lexical_question
from backend.app.search.bm25 import rank_passages as bm25
from training.dataset import normalized


def cases_for_split(rows, sources, split):
    documents = {}
    cases = []
    for row in rows:
        if row["split"] != split:
            continue
        group = row["document_group"]
        if group not in documents:
            source = sources[group]
            if source["split"] != split:
                raise ValueError(f"Source group {group} differs from its dataset split.")
            path = Path(source["path"])
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != row["document_id"]:
                raise ValueError(f"Source PDF differs for {group}.")
            document = ingest_pdf(raw, path.name)
            documents[group] = list(dict.fromkeys((passage.page, passage.text) for passage in document.passages))
        chunks = documents[group]
        gold = {(page, text) for page, text in chunks
                if any(cite["page"] == page and normalized(cite["excerpt"]) in normalized(text)
                       for cite in row["citations"])}
        question = row["instruction"]
        cases.append({
            "id": row["id"], "question": question, "chunks": chunks, "gold": gold,
            "answerable": row["status"] == "supported",
            "lexical": bm25(lexical_question(question), chunks),
        })
    if not cases:
        raise ValueError(f"No cases for split {split}.")
    return cases


def score_rankings(cases, rankings):
    ranks, missing_leads, records = [], [], []
    for case, ranked in zip(cases, rankings, strict=True):
        rank = next((index for index, (_, page, text) in enumerate(ranked, 1)
                     if (page, text) in case["gold"]), None)
        if case["answerable"]:
            ranks.append(rank)
        else:
            missing_leads.append(bool(ranked))
        records.append({
            "id": case["id"], "question": case["question"], "answerable": case["answerable"],
            "gold_chunk_available": bool(case["gold"]), "rank": rank,
            "top_pages": [page for _, page, _ in ranked[:3]],
        })
    if not ranks:
        raise ValueError("Retrieval scoring requires an answerable case.")
    return {
        "answerable": len(ranks), "gold_chunk_cases": sum(bool(case["gold"]) for case in cases),
        "first_hits": ranks.count(1), "top3_hits": sum(rank is not None and rank <= 3 for rank in ranks),
        "recall_at_1": ranks.count(1) / len(ranks),
        "recall_at_3": sum(rank is not None and rank <= 3 for rank in ranks) / len(ranks),
        "mrr": sum(1 / rank for rank in ranks if rank) / len(ranks),
        "missing": len(missing_leads), "missing_with_candidate": sum(missing_leads), "cases": records,
    }


def validation_loss(cases, rankings, temperature=0.07):
    """Use all comparable source chunks and their labeled positive matches."""
    losses = []
    for case, ranked in zip(cases, rankings, strict=True):
        if not case["gold"]:
            continue
        scores = {(page, text): score for score, page, text in ranked}
        default = -1.0 if ranked else 0.0
        logits = torch.tensor([scores.get(chunk, default) / temperature for chunk in case["chunks"]])
        positive = [index for index, chunk in enumerate(case["chunks"]) if chunk in case["gold"]]
        losses.append((logits.logsumexp(0) - logits[positive].logsumexp(0)).item())
    if not losses:
        raise ValueError("No validation evidence matched a source chunk.")
    return sum(losses) / len(losses), len(losses)
