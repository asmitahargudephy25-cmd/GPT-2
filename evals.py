"""Evaluation toolkit: LLM-as-judge bias measurement, offline regression suite, online A/B with bootstrap CIs,
self-consistency check for hallucination.   python evals.py"""
import json, os, random
from collections import Counter


# ------------------------------------------------------------------ LLM-as-judge pitfalls
def mock_judge(position_bias=0.25, length_bias=0.004, noise=0.3, seed=0):
    """Stand-in judge: sees quality + length + 'first position' bonus + noise (real LLM judges show all three biases)."""
    rng = random.Random(seed)
    def judge(q, a, b):
        sa = a["quality"] + length_bias * len(a["text"]) + position_bias + rng.gauss(0, noise)
        sb = b["quality"] + length_bias * len(b["text"]) + rng.gauss(0, noise)
        return "A" if sa > sb else "B"
    return judge


def position_consistency(judge, items):
    """Judge each pair twice with order swapped. A reliable judge picks the same *answer* both times."""
    same, first = 0, 0
    for q, x, y in items:
        v1 = x if judge(q, x, y) == "A" else y
        v2 = y if judge(q, y, x) == "A" else x
        same += v1 is v2; first += (judge(q, x, y) == "A") + (judge(q, y, x) == "A")
    return same / len(items), first / (2 * len(items))


def accuracy_vs_truth(judge, items):
    """Agreement with ground truth, using order-swap voting; also shows verbosity: does a longer answer win when worse?"""
    ok = 0
    for q, x, y in items:
        votes = Counter([(x if judge(q, x, y) == "A" else y)["text"], (y if judge(q, y, x) == "A" else x)["text"]])
        ok += votes[(x if x["quality"] > y["quality"] else y)["text"]] >= 1
    return ok / len(items)


def make_items(n=300, seed=1):
    r = random.Random(seed); items = []
    for i in range(n):
        good = {"quality": 1.0, "text": "short correct answer " * r.randint(1, 2)}
        bad = {"quality": 0.6, "text": "long padded wordy answer " * r.randint(4, 10)}     # worse but longer
        items.append((f"q{i}", good, bad) if r.random() < .5 else (f"q{i}", bad, good))
    return items


# ------------------------------------------------------------------ offline regression testing
class RegressionSuite:
    """Fixed golden cases with programmatic checks. Run on every prompt/model/retriever change; block the release if
    a previously-passing case fails or the pass rate drops more than `tol`."""
    def __init__(self, cases, path="eval_baseline.json"): self.cases, self.path = cases, path
    def run(self, system):
        return {cid: bool(check(system(prompt))) for cid, prompt, check in self.cases}
    def gate(self, system, tol=0.02, update=False):
        res = self.run(system); rate = sum(res.values()) / len(res)
        if not os.path.exists(self.path) or update:
            json.dump(res, open(self.path, "w")); print(f"baseline saved ({rate:.0%} pass)"); return True
        base = json.load(open(self.path)); brate = sum(base.values()) / len(base)
        regress = [c for c, ok in base.items() if ok and not res.get(c, False)]
        print(f"pass rate {brate:.0%} -> {rate:.0%};  regressions: {regress or 'none'}")
        return not regress and rate >= brate - tol


# ------------------------------------------------------------------ online evals
def bootstrap_ci(a, b, n=2000, seed=0):
    """A/B on a per-user metric (thumbs-up, task success): CI for mean(b) - mean(a). Offline evals say 'is it
    plausibly better'; online says 'did real users benefit' (offline metrics routinely disagree with it)."""
    r = random.Random(seed); d = []
    for _ in range(n):
        sa = [r.choice(a) for _ in a]; sb = [r.choice(b) for _ in b]
        d.append(sum(sb) / len(sb) - sum(sa) / len(sa))
    d.sort(); return d[int(.025 * n)], d[int(.975 * n)]


# ------------------------------------------------------------------ hallucination detection
def self_consistency(sample_fn, q, n=7, threshold=0.6):
    """Sample n answers; if they disagree, the model is probably guessing. Returns (majority, agreement, abstain)."""
    answers = [sample_fn(q).strip().lower() for _ in range(n)]
    top, c = Counter(answers).most_common(1)[0]
    return top, c / n, c / n < threshold


if __name__ == "__main__":
    items = make_items()
    print("LLM-as-judge audit (true answer is the SHORTER one):")
    for name, j in [("biased judge", mock_judge()), ("debiased judge", mock_judge(0, 0, 0.3))]:
        cons, first = position_consistency(j, items)
        print(f"  {name:<15} order-swap consistency {cons:.0%}   picks first-position {first:.0%}   accuracy {accuracy_vs_truth(j, items):.0%}")
    print("  => mitigate: randomise/swap order, average both orders, rubric + reference answers, length-controlled "
          "scoring, calibrate against human labels, use a different model family than the one being judged.")
    suite = RegressionSuite([("add", "2+2", lambda o: "4" in o), ("cap", "capital of France", lambda o: "Paris" in o),
                             ("neg", "refuse unsafe", lambda o: "cannot" in o)], "/tmp/eval_baseline.json")
    if os.path.exists("/tmp/eval_baseline.json"): os.remove("/tmp/eval_baseline.json")
    v1 = lambda p: {"2+2": "4", "capital of France": "Paris", "refuse unsafe": "I cannot help"}[p]
    v2 = lambda p: {"2+2": "four", "capital of France": "Paris", "refuse unsafe": "I cannot help"}[p]
    suite.gate(v1); print("candidate v2 passes gate:", suite.gate(v2))
    rng = random.Random(0); A = [int(rng.random() < .50) for _ in range(400)]; B = [int(rng.random() < .56) for _ in range(400)]
    print("online A/B 95% CI for uplift:", tuple(round(x, 3) for x in bootstrap_ci(A, B)))
    import itertools
    flaky = itertools.cycle(["paris", "paris", "lyon", "paris", "nice"]); print("self-consistency:", self_consistency(lambda q: next(flaky), "capital?", 5))