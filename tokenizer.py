"""Byte-level BPE from scratch (GPT-2 style: regex pre-split, merges learned on bytes)."""
import pickle, re
from collections import Counter

PAT = re.compile(r""" ?\w+| ?[^\w\s]+|\s+""")


class BPE:
    def __init__(self):
        self.merges = {}                                   # (id_a, id_b) -> new_id, in learned order
        self.vocab = {i: bytes([i]) for i in range(256)}   # id -> bytes
        self._cache = {}

    @staticmethod
    def _merge(ids, pair, new):
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new); i += 2
            else:
                out.append(ids[i]); i += 1
        return out

    def train(self, text, vocab_size):
        words = Counter(PAT.findall(text))
        seqs = {w: list(w.encode("utf-8")) for w in words}
        for new in range(256, vocab_size):
            counts = Counter()
            for w, ids in seqs.items():
                for p in zip(ids, ids[1:]):
                    counts[p] += words[w]
            if not counts:
                break
            pair = counts.most_common(1)[0][0]
            for w in seqs:
                seqs[w] = self._merge(seqs[w], pair, new)
            self.merges[pair] = new
            self.vocab[new] = self.vocab[pair[0]] + self.vocab[pair[1]]

    def _encode_chunk(self, chunk):
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))  # earliest-learned merge first
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        self._cache[chunk] = ids
        return ids

    def encode(self, text):
        return [t for c in PAT.findall(text) for t in self._encode_chunk(c)]

    def decode(self, ids):
        return b"".join(self.vocab[int(i)] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump((self.merges, self.vocab), f)

    @classmethod
    def load(cls, path):
        t = cls()
        with open(path, "rb") as f:
            t.merges, t.vocab = pickle.load(f)
        return t


if __name__ == "__main__":
    t = BPE()
    t.train("the cat sat on the mat. the cat ate. " * 50, 300)
    s = "the cat sat 12345"
    ids = t.encode(s)
    assert t.decode(ids) == s
    print(len(s), "chars ->", len(ids), "tokens:", [t.vocab[i] for i in ids])