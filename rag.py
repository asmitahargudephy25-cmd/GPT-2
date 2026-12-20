"""RAG end to end, dependency-light: chunking -> embeddings (hashed TF-IDF; swap in a real model) -> dense + BM25
retrieval -> reciprocal-rank fusion -> reranking -> grounded generation. Includes failure-mode demos.
   python rag.py"""
import math, re, zlib
from collections import Counter
import numpy as np

STOP = set("a an the of to in on and or is are was were be for with as by at from that this it its which who what".split())
tokens = lambda s: [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


# ------------------------------------------------------------------ 1. chunking
def chunk_words(text, size=60, overlap=15):
    """Fixed windows with overlap. Too small => answer split across chunks; too big => diluted embeddings."""
    w = text.split(); step = max(1, size - overlap)
    return [" ".join(w[i:i + size]) for i in range(0, max(1, len(w) - overlap), step)]


def chunk_sentences(text, max_words=60):
    """Sentence-aware: never cuts mid-sentence."""
    out, cur = [], []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        if cur and sum(len(x.split()) for x in cur) + len(s.split()) > max_words:
            out.append(" ".join(cur)); cur = []
        cur.append(s)
    return out + ([" ".join(cur)] if cur else [])


# ------------------------------------------------------------------ 2. embeddings
class HashEmbedder:
    """Signed hashed bag-of-words (+bigrams), L2-normalised. Lexical, not semantic - a stand-in with the same interface
    as a real encoder. For real embeddings use STEmbedder (pip install sentence-transformers)."""
    def __init__(self, dim=1024): self.dim = dim
    def embed(self, texts):
        M = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            tk = tokens(t)
            for f in tk + [a + "_" + b for a, b in zip(tk, tk[1:])]:
                h = zlib.crc32(f.encode()); M[i, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        n = np.linalg.norm(M, axis=1, keepdims=True); return M / np.maximum(n, 1e-9)


class STEmbedder:
    def __init__(self, name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(name)
    def embed(self, texts): return self.m.encode(texts, normalize_embeddings=True)


# ------------------------------------------------------------------ 3. retrieval
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tk = [tokens(d) for d in docs]; self.k1, self.b = k1, b
        self.avg = sum(map(len, self.tk)) / len(self.tk); N = len(docs)
        df = Counter(w for t in self.tk for w in set(t))
        self.idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = [Counter(t) for t in self.tk]
    def scores(self, q):
        s = np.zeros(len(self.tk))
        for i, (tf, t) in enumerate(zip(self.tf, self.tk)):
            for w in tokens(q):
                if w in tf:
                    s[i] += self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * len(t) / self.avg))
        return s


class Retriever:
    def __init__(self, chunks, embedder=None):
        self.chunks, self.emb = chunks, embedder or HashEmbedder()
        self.E, self.bm25 = self.emb.embed(chunks), BM25(chunks)
    def dense(self, q, k=10): return list(np.argsort(-(self.E @ self.emb.embed([q])[0]))[:k])
    def sparse(self, q, k=10): return list(np.argsort(-self.bm25.scores(q))[:k])
    def hybrid(self, q, k=10, c=60):
        """Reciprocal-rank fusion: robust way to merge rankings with incomparable scores."""
        f = Counter()
        for ranking in (self.dense(q, 50), self.sparse(q, 50)):
            for r, i in enumerate(ranking): f[int(i)] += 1 / (c + r + 1)
        return [i for i, _ in f.most_common(k)]


# ------------------------------------------------------------------ 4. reranking
def rerank(query, idxs, chunks, scorer=None):
    """Second stage: score (query, chunk) *jointly* on the small candidate set. Default = lexical cross-scorer;
    swap in sentence_transformers.CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2').predict for the real thing."""
    qt = set(tokens(query)); qb = {a + "_" + b for a, b in zip(tokens(query), tokens(query)[1:])}
    def default(c):
        ct = tokens(c); cb = {a + "_" + b for a, b in zip(ct, ct[1:])}
        return len(qt & set(ct)) / (len(qt) + 1e-9) + 0.5 * len(qb & cb) / (len(qb) + 1e-9) - 0.001 * len(ct)
    sc = scorer or default
    return sorted(idxs, key=lambda i: -sc(chunks[i]) if scorer is None else -sc(query, chunks[i]))


# ------------------------------------------------------------------ 5. generation (grounded)
def build_prompt(q, ctxs):
    ctx = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(ctxs))
    return (f"Answer ONLY from the context. Cite sources like [1]. If the context does not contain the answer, "
            f"say \"I don't know\".\n\nContext:\n{ctx}\n\nQuestion: {q}\nAnswer:")


def support(sentence, ctxs):
    """Fraction of a sentence's content words found in the context - a crude groundedness check."""
    w = set(tokens(sentence)); ctx = set(tokens(" ".join(ctxs)))
    return len(w & ctx) / max(len(w), 1)


def answer(llm, q, retriever, k=3, min_support=0.6):
    """llm: callable(prompt)->str (plug in any model). Mitigations: refuse when retrieval is weak; verify answer
    sentences against the retrieved text; abstain if unsupported."""
    idxs = rerank(q, retriever.hybrid(q, 10), retriever.chunks)[:k]
    ctxs = [retriever.chunks[i] for i in idxs]
    if max(BM25(ctxs).scores(q)) < 1e-9: return "I don't know (nothing relevant retrieved).", ctxs
    out = llm(build_prompt(q, ctxs))
    sents = [s for s in re.split(r"(?<=[.!?])\s+", out) if s.strip()]
    if any(support(re.sub(r"\[\d+\]", "", s), ctxs) < min_support for s in sents):
        return "I don't know (answer was not supported by the sources).", ctxs
    return out, ctxs


def recall_at_k(retriever, qa, k=3, mode="hybrid"):
    f = getattr(retriever, mode)
    return sum(any(ans.lower() in retriever.chunks[i].lower() for i in f(q, k)) for q, ans in qa) / len(qa)


# ------------------------------------------------------------------ demo
if __name__ == "__main__":
    doc = ("The Zephyr-9 drone has a maximum flight time of 42 minutes. Its battery is a 6S lithium polymer pack rated at "
           "5200 mAh. The airframe is made of carbon fibre and weighs 1.8 kg. The flight controller runs PX4 firmware. "
           "Firmware updates are delivered over USB-C. The maximum payload is 2.5 kg. Operating temperature ranges from "
           "minus 10 to 45 degrees Celsius. The gimbal supports 4K video at 60 frames per second. The warranty lasts 24 "
           "months and excludes crash damage. Returns are accepted within 30 days of purchase.")
    qa = [("How long can the Zephyr-9 fly?", "42 minutes"), ("What battery does it use?", "6S lithium polymer"),
          ("What is the maximum payload?", "2.5 kg"), ("How long is the warranty?", "24 months"),
          ("What firmware does the controller run?", "PX4")]
    print("Failure mode 1 - chunk size (recall@1, answer string must be inside the retrieved chunk):")
    for size in (8, 20, 60, 400):
        r = Retriever(chunk_words(doc, size, size // 4)); print(f"  chunk={size:>3} words ({len(r.chunks):>2} chunks): recall@1 = {recall_at_k(r, qa, 1):.0%}")
    r = Retriever(chunk_sentences(doc, 30))
    print(f"  sentence-aware (<=30 words): recall@1 = {recall_at_k(r, qa, 1):.0%}")
    print("\nHybrid vs dense vs sparse (recall@2):", {m: f"{recall_at_k(r, qa, 2, m):.0%}" for m in ("dense", "sparse", "hybrid")})

    extractive = lambda prompt: max(re.split(r"(?<=[.!?])\s+", prompt.split("Context:")[1].split("Question:")[0]),
                                    key=lambda s: support(prompt.split("Question:")[1], [s]))
    print("\nEnd to end (extractive stand-in for an LLM):")
    for q in ["How long can the Zephyr-9 fly?", "What is the price of the Zephyr-9?"]:
        a, _ = answer(extractive, q, r); print(f"  Q: {q}\n  A: {a.strip()[:110]}")
    print("  ^ 2nd answer is FAILURE MODE 2: grounded but irrelevant. Retrieval always returns the 'nearest' chunk, so without a "
          "relevance threshold (e.g. on a cross-encoder score) the system answers a different question confidently.")
    hallucinator = lambda prompt: "The Zephyr-9 costs 1999 dollars and ships with a free spare battery."
    print("  Hallucinating LLM + groundedness check ->", answer(hallucinator, "What is the price of the Zephyr-9?", r)[0])
    print("\nOther failure modes to test next: stale index, conflicting chunks, multi-hop questions, "
          "tables/PDF parsing losses, query/document vocabulary mismatch (needs real embeddings), prompt injection in documents.")