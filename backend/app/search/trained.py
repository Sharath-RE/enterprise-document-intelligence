"""Opt-in adapter for the local dual-encoder checkpoint."""
import json
import math

from backend.app.search.bm25 import rank_passages as bm25
from backend.app.search.semantic import fuse_matches
from training.dual_encoder import load_checkpoint, rank_passages


def trained_fusion(lexical, semantic, policy):
    if lexical and lexical[0][0] < policy["lexical_floor"]:
        lexical = []
    return fuse_matches(lexical, [item for item in semantic if item[0] >= policy["semantic_floor"]],
                        policy["lexical_weight"])


class TrainedRetriever:
    def __init__(self, path):
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.get("format") != "trained_hybrid_v1":
            raise ValueError("Unsupported trained retrieval configuration.")
        self.policy = config["fusion"]
        if (not all(math.isfinite(self.policy[key]) for key in ("lexical_weight", "lexical_floor", "semantic_floor"))
                or self.policy["lexical_weight"] <= 0 or self.policy["lexical_floor"] < 0
                or not -1 <= self.policy["semantic_floor"] <= 1):
            raise ValueError("Invalid trained fusion policy.")
        self.model, self.vocabulary = load_checkpoint(path.parent / config["checkpoint"])

    def rank(self, question, lexical_query, chunks):
        lexical = bm25(lexical_query, chunks)
        semantic = rank_passages(self.model, self.vocabulary, question, chunks)
        return trained_fusion(lexical, semantic, self.policy)
