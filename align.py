"""Pretraining -> SFT -> DPO -> RL with verifiable rewards, on a toy task you can check by program: 2-digit addition.

  stage 1 pretrain : plain next-token learning on noisy data (30% of answers are wrong, like the web)
  stage 2 SFT      : clean demonstrations; loss only on the answer tokens
  stage 3 DPO      : learn from pairs (correct answer preferred over a wrong one) against a frozen reference model
  stage 4 GRPO     : sample answers, reward 1 if a verifier says correct, reinforce above-average samples

  python align.py          (~2 min on CPU)       python align.py --fast     (smoke test)

Every example has the same fixed length, so no padding is needed:
    prompt "Q: 05+07=\\nA: " (13 bytes)  +  answer "012\\n" (4 bytes)
"""
import argparse
import copy
import random

import torch
import torch.nn.functional as F

from gpt import GPT, GPTConfig
from inference import generate

PROMPT_LEN, ANSWER_LEN = 13, 4


def encode(text):                                  # byte-level: every character is its own token (vocab 256)
    return list(text.encode())


def make_prompt(a, b):
    return f"Q: {a:02d}+{b:02d}=\nA: "


def make_answer(total):
    return f"{total:03d}\n"


def split_problems(seed=0):
    problems = [(a, b) for a in range(100) for b in range(100)]
    random.Random(seed).shuffle(problems)
    return problems[:8000], problems[8000:]        # train / held-out test


def build_batch(problems, noise=0.0, wrong=False):
    """Token ids (batch, 17). noise = chance an answer is wrong; wrong=True forces every answer wrong."""
    rows = []
    for a, b in problems:
        total = a + b
        if wrong or random.random() < noise:
            total = (total + random.randint(1, 20)) % 199          # never equals the true sum
        rows.append(encode(make_prompt(a, b) + make_answer(total)))
    return torch.tensor(rows)


def answer_logprobs(model, ids):
    """log P(each answer token | everything before it), shape (batch, 4). The prompt tokens are ignored."""
    logits = model(ids[:, :-1])[0]
    logp = F.log_softmax(logits.float(), dim=-1).gather(-1, ids[:, 1:, None])[..., 0]
    return logp[:, PROMPT_LEN - 1:]


@torch.no_grad()
def accuracy(model, test_problems, n=500):
    """Greedy-decode the answer for held-out problems; exact match required."""
    model.eval()
    problems = test_problems[:n]
    prompts = torch.tensor([encode(make_prompt(a, b)) for a, b in problems])
    out = generate(model, prompts, ANSWER_LEN, temperature=0)
    correct = sum(bytes(row[PROMPT_LEN:].tolist()).decode(errors="ignore") == make_answer(a + b)
                  for row, (a, b) in zip(out, problems))
    return correct / len(problems)


def train_stage(model, name, steps, lr, loss_fn, test):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    for _ in range(steps):
        loss = loss_fn()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    print(f"{name:<30} held-out accuracy: {accuracy(model, test):.1%}")


def main(fast=False):
    torch.manual_seed(0); random.seed(0)
    train, test = split_problems()
    scale = 0.1 if fast else 1.0                    # shrink every stage for a quick smoke test
    model = GPT(GPTConfig(vocab_size=256, block_size=32, n_layer=4, n_head=4, n_embd=128))
    batch_size = 64

    # ---- stage 1: pretraining (loss on every token, noisy data)
    def pretrain_loss():
        ids = build_batch(random.sample(train, batch_size), noise=0.3)
        return model(ids[:, :-1], ids[:, 1:])[1]
    train_stage(model, "1. pretrained (noisy data)", int(500 * scale), 1e-3, pretrain_loss, test)

    # ---- stage 2: supervised fine-tuning (clean data, loss only on answers)
    def sft_loss():
        ids = build_batch(random.sample(train, batch_size))
        return -answer_logprobs(model, ids).mean()
    train_stage(model, "2. + SFT (clean answers)", int(150 * scale), 3e-4, sft_loss, test)

    # ---- stage 3: DPO.  loss = -log sigmoid( beta * [(logpi(good) - logpi(bad)) - (logref(good) - logref(bad))] )
    reference = copy.deepcopy(model).eval()
    for p in reference.parameters():
        p.requires_grad = False

    def dpo_loss(beta=0.1):
        problems = random.sample(train, 64)
        good, bad = build_batch(problems), build_batch(problems, wrong=True)
        policy_margin = answer_logprobs(model, good).sum(1) - answer_logprobs(model, bad).sum(1)
        with torch.no_grad():
            reference_margin = answer_logprobs(reference, good).sum(1) - answer_logprobs(reference, bad).sum(1)
        return -F.logsigmoid(beta * (policy_margin - reference_margin)).mean()
    train_stage(model, "3. + DPO (correct > wrong)", int(100 * scale), 1e-5, dpo_loss, test)

    # ---- stage 4: GRPO. For each prompt sample G answers; reward = verifier says correct;
    #      advantage = reward minus the group's average (normalised); raise probability of above-average answers.
    def grpo_loss(n_prompts=32, group=8):
        problems = random.sample(train, n_prompts)
        prompts = torch.tensor([encode(make_prompt(a, b)) for a, b in problems]).repeat_interleave(group, 0)
        samples = generate(model, prompts, ANSWER_LEN, temperature=1.0)
        truths = [make_answer(a + b) for a, b in problems for _ in range(group)]
        rewards = torch.tensor([float(bytes(s[PROMPT_LEN:].tolist()).decode(errors="ignore") == t)
                                for s, t in zip(samples, truths)]).view(n_prompts, group)
        advantage = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)
        model.train()
        return -(advantage.flatten().detach() * answer_logprobs(model, samples).sum(1)).mean()
    train_stage(model, "4. + GRPO (verifiable reward)", int(100 * scale), 2e-5, grpo_loss, test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    main(parser.parse_args().fast)