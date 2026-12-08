"""Task R1: embed both chunk variants and build the FAISS + BM25 indexes (paid once, cached)."""
from f1copilot import index, llm

if __name__ == "__main__":
    for variant in ("B", "A"):
        print(f"variant {variant}:")
        counts = index.build(variant)
        print(f"  index sizes: {counts}")
    llm.cost.report("embedding")
