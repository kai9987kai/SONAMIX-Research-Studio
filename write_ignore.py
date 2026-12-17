"""Train and replay selective streaming memory on frozen SONAMIX hosts."""

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
from pathlib import Path
import platform
import random
import re

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from sonamix import ANSWER, HOSTS, SEEDS, Host, metrics


KEYS = ("amber", "cobalt", "jade")
VALUES = tuple(choice.strip() for choice in ANSWER)
TEMPLATES = {
    "train": (
        "{status} route bulletin for {key}. Direction: {value}.",
        "For {key}, file this {status} assignment pointing {value}.",
        "Desk note ({status}) names {key} and sets it to {value}.",
    ),
    "heldout": (
        "Intake stamped {status}. The {key} lane was set toward {value}.",
        "Routing desk sends {key} to the {value} side ({status} copy).",
        "Put {key} down for {value} in this {status} dispatch.",
    ),
}
QUERIES = {
    "train": "What is the active route for {key}, left or right? The answer is",
    "heldout": "Recall the confirmed assignment for {key}. Left or right? Answer:",
}
SPLITS = ("heldout", "stress")
ARMS = ("selective", "always_write", "gru")
STEPS = 240
BATCH_SIZE = 32
LEARNING_RATE = 0.005
STREAM_SEEDS = {"train": 8191, "heldout": 16411, "stress": 22051}
PAIR_COUNTS = {"train": 120, "heldout": 48}
EXTRA_EVENTS = 12
AUDIT_ROWS = 8
SCHEMA = 1


@dataclass(frozen=True)
class Event:
    text: str
    key: int
    signed: bool
    value: int


@dataclass(frozen=True)
class Episode:
    events: tuple[Event, ...]
    key: int
    query: str
    value: int


def render(split, style, key, signed, value):
    return Event(TEMPLATES[split][style].format(status="SIGNED" if signed else "DRAFT",
                                              key=KEYS[key], value=VALUES[value]),
                 key, signed, value)


def make_episodes(split, pairs, seed):
    """Each pair differs only in the latest signed event for the queried key."""
    rng = random.Random(seed)
    rows = []
    for pair in range(pairs):
        key = pair % len(KEYS)
        others = [other for other in range(len(KEYS)) if other != key]
        before = [(other, True, rng.randrange(2)) for other in range(len(KEYS))]
        before.append((rng.randrange(len(KEYS)), False, rng.randrange(2)))
        rng.shuffle(before)
        after = [(other, True, rng.randrange(2)) for other in others]
        after.append((key, False, rng.randrange(2)))
        rng.shuffle(after)
        records = before + [(key, True, 0)] + after
        # Vary the location of the focal write without adding a later write for its key.
        focal = rng.randrange(len(before), len(records))
        records.insert(focal, records.pop(len(before)))
        styles = [rng.randrange(len(TEMPLATES[split])) for _ in records]
        query = QUERIES[split].format(key=KEYS[key])
        for value in (0, 1):
            events = tuple(render(split, style, address, signed, value if i == focal else bit)
                           for i, (style, (address, signed, bit))
                           in enumerate(zip(styles, records)))
            rows.append(Episode(events, key, query, value))
    return rows


def extend_episodes(rows, seed, extra_events=EXTRA_EVENTS):
    """Append the same longer, write-heavy suffix to both halves of each pair."""
    rng = random.Random(seed)
    extended = []
    for left, right in zip(rows[::2], rows[1::2]):
        others = [key for key in range(len(KEYS)) if key != left.key]
        suffix = []
        for step in range(extra_events):
            signed = step % 3 != 2
            key = rng.choice(others) if signed else left.key
            suffix.append(render("heldout", rng.randrange(len(TEMPLATES["heldout"])),
                                 key, signed, rng.randrange(2)))
        for row in (left, right):
            extended.append(Episode(row.events + tuple(suffix), row.key, row.query, row.value))
    return extended


def parse_record(text):
    tokens = set(re.findall(r"\b\w+\b", text))
    keys = tokens.intersection(KEYS)
    values = tokens.intersection(VALUES)
    status = tokens.intersection(("SIGNED", "DRAFT"))
    if len(keys) != 1 or len(values) != 1 or len(status) != 1:
        raise ValueError(f"Ambiguous route record: {text!r}")
    return KEYS.index(keys.pop()), "SIGNED" in status, VALUES.index(values.pop())


def explicit_memory(rows, ignore_drafts=True):
    predictions = []
    for row in rows:
        slots = {}
        for event in row.events:
            key, signed, value = parse_record(event.text)
            if signed or not ignore_drafts:
                slots[key] = value
        predictions.append(slots[row.key])
    return torch.tensor(predictions)


@dataclass(frozen=True)
class Batch:
    features: torch.Tensor
    keys: torch.Tensor
    signed: torch.Tensor
    values: torch.Tensor
    query_keys: torch.Tensor
    labels: torch.Tensor


def encode(host, rows):
    return Batch(
        torch.stack([torch.stack([host.feature(event.text) for event in row.events])
                     for row in rows]),
        torch.tensor([[event.key for event in row.events] for row in rows]),
        torch.tensor([[event.signed for event in row.events] for row in rows], dtype=torch.float32),
        torch.tensor([[event.value for event in row.events] for row in rows], dtype=torch.float32),
        torch.tensor([row.key for row in rows]),
        torch.tensor([row.value for row in rows]),
    )


class Memory(nn.Module):
    """Decode a frozen activation and update explicit slots or a recurrent control."""

    def __init__(self, width, arm):
        super().__init__()
        self.arm = arm
        self.encoder = nn.Linear(width, 8)
        self.key = nn.Linear(8, len(KEYS))
        self.gate = nn.Linear(8, 1)
        self.value = nn.Linear(8, 1)
        if arm == "gru":
            self.core = nn.GRU(8, 8, batch_first=True)
            self.read = nn.Linear(8, len(KEYS))

    def decode(self, events):
        features = self.encoder(F.layer_norm(events, (events.shape[-1],))).tanh()
        return features, self.key(features), self.gate(features).squeeze(-1), self.value(features).squeeze(-1)

    def step(self, decoded, state=None, force_write=False):
        features, keys, gate, value = decoded
        if self.arm == "gru":
            _, state = self.core(features.unsqueeze(1), state)
            return state

        key_weight = F.one_hot(keys.argmax(-1), len(KEYS)).to(keys.dtype)
        # Keep hard writes in the forward pass while allowing soft routing gradients.
        if self.training:
            key_prob = keys.softmax(-1)
            key_weight = key_weight + (key_prob - key_prob.detach())
        if self.arm == "selective" and not force_write:
            gate_weight = (gate >= 0).to(gate.dtype)
            if self.training:
                gate_prob = gate.sigmoid()
                gate_weight = gate_weight + (gate_prob - gate_prob.detach())
            key_weight = key_weight * gate_weight.unsqueeze(-1)
        if state is None:
            state = torch.zeros_like(keys)
        return state + key_weight * (value.unsqueeze(-1) - state)

    def recall(self, state, query_keys):
        slots = self.read(state[0]) if self.arm == "gru" else state
        return slots.gather(1, query_keys.unsqueeze(1)).squeeze(1)

    def forward(self, events, query_keys, force_write=False):
        decoded = self.decode(events)
        if self.arm == "gru":
            _, state = self.core(decoded[0])
        else:
            state = None
            for frame in zip(*(tensor.unbind(1) for tensor in decoded)):
                state = self.step(frame, state, force_write)
        return self.recall(state, query_keys), decoded[1:]


def fit(width, arm, train, seed):
    torch.manual_seed(seed)
    model = Memory(width, arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    draws = torch.Generator().manual_seed(seed + 700)
    for _ in range(STEPS):
        i = torch.randint(len(train.labels), (BATCH_SIZE,), generator=draws)
        recall, (keys, signed, values) = model(train.features[i], train.query_keys[i])
        loss = (F.binary_cross_entropy_with_logits(recall, train.labels[i].float())
                + F.cross_entropy(keys.transpose(1, 2), train.keys[i])
                + F.binary_cross_entropy_with_logits(signed, train.signed[i])
                + F.binary_cross_entropy_with_logits(values, train.values[i]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def record(pred, target):
    return {**metrics(pred, target), "decisions": "".join(map(str, pred.int().tolist()))}


@torch.no_grad()
def score(model, data, force_write=False):
    recall, (keys, signed, values) = model(data.features, data.query_keys, force_write)
    signed_pred = signed >= 0
    actual_signed = data.signed.bool()
    return {
        "memory": record(recall >= 0, data.labels),
        "decoder": {
            "address_correct": int((keys.argmax(-1) == data.keys).sum()),
            "value_correct": int(((values >= 0) == data.values).sum()),
            "signed_accepted": int((signed_pred & actual_signed).sum()),
            "signed_total": int(actual_signed.sum()),
            "drafts_ignored": int((~signed_pred & ~actual_signed).sum()),
            "draft_total": int((~actual_signed).sum()),
        },
    }


class HookAudit:
    """Fixed readout from a recalled bit to the host's two-token choice."""

    def __init__(self, host, rows):
        self.host = host
        self.readouts = {}
        axis = (host.head[1] - host.head[0]) * host.model.model.norm.weight
        axis = axis / axis.norm()
        with torch.no_grad():
            for query in dict.fromkeys(row.query for row in rows):
                feature = host.feature(query)
                off = host.live(query)
                expected_off = host.choices(feature)
                torch.testing.assert_close(off[host.ids], expected_off, atol=5e-5, rtol=1e-5)
                observed = []
                errors = []
                for bit in (0, 1):
                    delta = axis * (abs(feature.dot(axis)) + 2 * feature.norm()) * (2 * bit - 1)
                    expected = host.choices(feature + delta)
                    on = host.live(query, delta)[host.ids]
                    torch.testing.assert_close(on, expected, atol=5e-5, rtol=1e-5)
                    assert int(on.argmax()) == bit
                    assert torch.equal(off, host.live(query)), "unhooked logits changed"
                    observed.append(int(on.argmax()))
                    errors.append(float((on - expected).abs().max()))
                self.readouts[query] = (int(off[host.ids].argmax()), observed, max(errors))

    def baseline(self, rows, labels):
        pred = torch.tensor([self.readouts[row.query][0] for row in rows])
        return record(pred, labels)

    def emitted(self, rows, labels, memory):
        pred = torch.tensor([self.readouts[row.query][1][int(bit)]
                             for row, bit in zip(rows, memory["decisions"], strict=True)])
        return record(pred, labels)

    @torch.no_grad()
    def stream(self, model, rows, data):
        # Stream actual host activations one frame at a time and verify the batched path.
        examples = rows[:AUDIT_ROWS]
        state = None
        for events in zip(*(row.events for row in examples)):
            frame = torch.stack([self.host.feature(event.text) for event in events])
            state = model.step(model.decode(frame), state)
        key = data.query_keys[:len(examples)]
        observed = model.recall(state, key)
        expected, _ = model(data.features[:len(examples)], key)
        torch.testing.assert_close(observed, expected, atol=1e-5, rtol=1e-5)
        assert torch.equal(observed >= 0, expected >= 0)
        return len(examples)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def episode_hash(rows):
    text = json.dumps([(tuple(e.text for e in r.events), r.key, r.query, r.value) for r in rows],
                      separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()


def restore(width, arm, checkpoint, expected_sha256):
    if file_hash(checkpoint) != expected_sha256:
        raise ValueError(f"Checkpoint digest mismatch: {checkpoint}")
    model = Memory(width, arm).eval()
    model.load_state_dict(load_file(str(checkpoint)))
    return model


def assess(name, host, rows, data, results_dir, seeds, expected=None):
    audit = HookAudit(host, rows["heldout"])
    baselines = {}
    for split in SPLITS:
        labels = data[split].labels
        episodes = rows[split]
        baselines[split] = {
            "short_context": audit.baseline(episodes, labels),
            "explicit_signed": record(explicit_memory(episodes), labels),
            "explicit_always_write": record(explicit_memory(episodes, ignore_drafts=False), labels),
        }
    report = {
        "hook": {
            "query_bit_combinations": 2 * len(audit.readouts),
            "max_abs_logit_error": max(r[2] for r in audit.readouts.values()),
            "unhooked_logits_exact": True,
        },
        "baselines": baselines,
        "arms": {},
    }
    for arm in ARMS:
        report["arms"][arm] = []
        for index, seed in enumerate(seeds):
            checkpoint = results_dir / f"{name}-{arm}-{seed}.safetensors"
            if expected is None:
                model = fit(host.width, arm, data["train"], seed)
                save_file(model.state_dict(), str(checkpoint))
            else:
                prior = expected["arms"][arm][index]
                model = restore(host.width, arm, checkpoint, prior["checkpoint_sha256"])
            trial = {
                "seed": seed,
                "checkpoint": checkpoint.name,
                "checkpoint_sha256": file_hash(checkpoint),
                "parameters": sum(p.numel() for p in model.parameters()),
                "persistent_state_bytes": (8 if arm == "gru" else len(KEYS)) * 4,
                "training": score(model, data["train"]),
            }
            for split in SPLITS:
                trial[split] = evaluation = score(model, data[split])
                evaluation["host_choice"] = audit.emitted(rows[split], data[split].labels,
                                                          evaluation["memory"])
                evaluation["streaming_rows"] = audit.stream(model, rows[split], data[split])
                if arm == "selective":
                    evaluation["forced_write"] = score(model, data[split], force_write=True)["memory"]
            report["arms"][arm].append(trial)
            counts = [f"{trial[s]['memory']['both_correct']}/{trial[s]['memory']['pairs']}"
                      for s in SPLITS]
            print(name, arm, seed, *counts, flush=True)
    return report


@torch.no_grad()
def trace(host, model, rows, saved_choices, offset):
    selected = rows[offset:offset + 2]
    audit = HookAudit(host, selected)
    for i, row in enumerate(selected, start=offset):
        print(f"\nQuery {KEYS[row.key]} | expected {VALUES[row.value]}")
        print(f"{'#':>2}  {'Predicted action':<22} {'Slots (amber / cobalt / jade)':<33} Record")
        state = None
        for step, event in enumerate(row.events, start=1):
            decoded = model.decode(host.feature(event.text)[None, :])
            _, keys, gate, value = decoded
            state = model.step(decoded, state)
            action = (f"write {KEYS[int(keys.argmax())]} {VALUES[int(value.item() >= 0)]}"
                      if gate.item() >= 0 else "ignore")
            slots = " / ".join(f"{slot:+.2f}" for slot in state[0].tolist())
            print(f"{step:>2}  {action:<22} {slots:<33} {event.text}")
        bit = int(model.recall(state, torch.tensor([row.key])).item() >= 0)
        off, on, _ = audit.readouts[row.query]
        if on[bit] != int(saved_choices[i]):
            raise ValueError("Traced host decision differs from receipt")
        print(f"Recalled {VALUES[bit]} | host off {VALUES[off]} | host on {VALUES[on[bit]]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path, help="train into a new directory")
    destination.add_argument("--replay", type=Path, help="verify a report and replay its weights")
    destination.add_argument("--trace", type=Path, help="inspect a selective-memory pair from a receipt")
    parser.add_argument("--host", choices=(*HOSTS, "both"), default="both")
    parser.add_argument("--model-dir", type=Path, help="local pinned smol/ and qwen/ snapshots")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, choices=SEEDS, help="training seed to trace (default: 7)")
    parser.add_argument("--split", choices=SPLITS, help="split to trace (default: stress)")
    parser.add_argument("--pair", type=int, help="1-based pair to trace (default: 1)")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not args.trace and any(v is not None for v in (args.seed, args.split, args.pair)):
        parser.error("--seed, --split and --pair require --trace")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)

    rows = {split: make_episodes(split, PAIR_COUNTS[split], STREAM_SEEDS[split])
            for split in ("train", "heldout")}
    rows["stress"] = extend_episodes(rows["heldout"], STREAM_SEEDS["stress"])
    protocol = {
        "schema": SCHEMA,
        "keys": list(KEYS),
        "optimizer_steps": STEPS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seeds": list(SEEDS),
        "stream_seeds": STREAM_SEEDS,
        "splits": {split: {"rows": len(episodes), "events": len(episodes[0].events),
                           "sha256": episode_hash(episodes)} for split, episodes in rows.items()},
    }
    results_dir = args.out or args.replay or args.trace
    report_path = results_dir / "report.json"
    original = None
    if args.replay or args.trace:
        original = json.loads(report_path.read_text(encoding="utf-8"))
        if original["protocol"] != protocol:
            raise ValueError("Receipt protocol or episode digest differs from current code")
    else:
        results_dir.mkdir(parents=True, exist_ok=False)
    names = list(original["runs"] if original else HOSTS) if args.host == "both" else [args.host]
    if original and any(name not in original["runs"] for name in names):
        parser.error("requested host is absent from the receipt")
    if args.trace:
        split = args.split or "stress"
        pair = 1 if args.pair is None else args.pair
        if not 1 <= pair <= len(rows[split]) // 2:
            parser.error(f"--pair must be between 1 and {len(rows[split]) // 2}")
        names = names[:1]

    import transformers
    report = {
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "transformers": transformers.__version__, "platform": platform.platform(),
                    "threads": args.threads},
        "protocol": protocol,
        "runs": {},
    }
    for name in names:
        print("Loading", name, flush=True)
        host = Host(name, args.model_dir / name if args.model_dir else None)
        digest = host.digest()
        if not args.model_dir and getattr(host.model.config, "_commit_hash", None) != host.revision:
            raise ValueError(f"Unexpected model revision for {name}")
        expected = original["runs"][name] if original else None
        if expected and expected["host_tensor_sha256"] != digest:
            raise ValueError(f"Host tensor digest differs for {name}")
        if args.trace:
            seed = args.seed or SEEDS[0]
            prior = next(trial for trial in expected["arms"]["selective"] if trial["seed"] == seed)
            path = results_dir / f"{name}-selective-{seed}.safetensors"
            model = restore(host.width, "selective", path, prior["checkpoint_sha256"])
            trace(host, model, rows[split], prior[split]["host_choice"]["decisions"], (pair - 1) * 2)
            assert host.digest() == digest, "host tensors changed"
            return
        data = {split: encode(host, episodes) for split, episodes in rows.items()}
        result = assess(name, host, rows, data, results_dir, SEEDS, expected)
        assert host.digest() == digest, "host tensors changed"
        result.update(model=host.name, requested_revision=host.revision,
                      host_tensor_sha256=digest, host_unchanged=True)
        if expected:
            # Numeric error is bounded on each replay. Exact decisions and counts must match.
            result["hook"].pop("max_abs_logit_error")
            expected["hook"].pop("max_abs_logit_error")
            if result != expected:
                raise ValueError(f"Replay differs for {name}")
        report["runs"][name] = result
        del host, data
        gc.collect()
    if original:
        print("Replay verified:", ", ".join(names))
    else:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("Report:", report_path)


if __name__ == "__main__":
    main()
