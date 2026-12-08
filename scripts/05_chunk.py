"""Tasks C1 to C4: write chunks_A.jsonl and chunks_B.jsonl and check the chunk-count formula."""
from f1copilot import config
from f1copilot.chunk import Chunk, decision_text, expected_chunks, variant_a, variant_b
from f1copilot.parse_regs import RegulationArticle, write_jsonl
from f1copilot.schemas import StewardsDecision


def load(path, model):
    return [model.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


if __name__ == "__main__":
    articles = load(config.PROCESSED / "regulations.jsonl", RegulationArticle)
    decisions = load(config.PROCESSED / "decisions.jsonl", StewardsDecision)
    for name, chunks in (("A", variant_a(articles, decisions)), ("B", variant_b(articles, decisions))):
        write_jsonl(chunks, config.PROCESSED / f"chunks_{name}.jsonl")
        regs = [c for c in chunks if c.source == "regulations"]
        decs = [c for c in chunks if c.source == "decisions"]
        words = sum(c.n_words for c in chunks)
        print(f"variant {name}: {len(chunks)} chunks ({len(regs)} regulation, {len(decs)} decision), "
              f"{words:,} words stored, largest {max(c.n_words for c in chunks)} words")
    # C1 check: the window-count formula against actual decision chunk counts in variant A
    a_counts = {}
    for c in load(config.PROCESSED / "chunks_A.jsonl", Chunk):
        if c.source == "decisions":
            a_counts[c.doc_id] = a_counts.get(c.doc_id, 0) + 1
    off = [d.doc_id for d in decisions if a_counts.get(d.doc_id) != expected_chunks(len(decision_text(d).split()))]
    print(f"formula N = ceil(L/(C-O)) matches {len(decisions) - len(off)}/{len(decisions)} decisions")
