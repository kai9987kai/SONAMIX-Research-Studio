"""CPU-first SONAMIX experiment: recurrent adapters on frozen causal LMs."""
import argparse
import hashlib
import json
import platform
import random
import gc
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HOSTS = {
    "smol": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}
SEEDS = (7, 17, 37)
ANSWER = (" left", " right")
VOCAB = {
    "train": (
        ("Route record: use the {} door.", "The designated exit is {}.", "Your assigned path is {}."),
        ("The clock ticks.", "A light hums.", "The floor is level.", "A fan spins.", "The paint is dry."),
        ("Which way? Answer left or right. The answer is", "Choose left or right. Go"),
    ),
    "target": (
        ("The map labels the {} door as the exit.", "The route card sends you {}."),
        ("The lamp flickers.", "The window is open.", "A wood panel rattles.", "Someone coughs."),
        ("Which way did the card say, left or right? Answer:", "Pick the remembered side. Go"),
    ),
    "test": (
        ("The guide reserved the {} passage.", "Remember: the marked gateway is {}."),
        ("Rain hits glass.", "A cart rolls past.", "A bell chimes.", "The hall grows dim.", "The air cools."),
        ("Which exit is correct, left or right? Answer:", "Name the remembered way, left or right. It is"),
    ),
}


def make_split(split, n, seed, gated=False, normalized=False):
    """Balanced counterfactual pairs with identical questions and distractors."""
    if n <= 0 or n % 2:
        raise ValueError("n must be positive and even")
    rng = random.Random(seed)
    cue, distractors, prompts = VOCAB[split]
    if gated:
        cue = {
            "train": ("Remember this route code: {}", "The warehouse route is {}"),
            "target": ("The register entry says {}", "The guide points {}"),
            "test": ("The dispatch card reads {}", "Use this marked lane: {}"),
        }[split]
    if normalized and split == "test":
        cue = ("The control slip names this branch: {}", "The signed gate permit says {}")
    result = []
    for _ in range(n // 2):
        style = rng.choice(cue)
        noise = tuple(rng.choice(distractors) for _ in range(2 if split == "train" else 4))
        question = rng.choice(prompts)
        for y in (0, 1):
            result.append(((style.format(ANSWER[y].strip()), *noise), question, y))
    return result


class Plug(nn.Module):
    def __init__(self, width, normalized=False):
        super().__init__()
        self.normalized = normalized
        self.read = nn.Linear(width, 8, bias=False)
        self.core = nn.GRU(8, 8, batch_first=True)
        self.write = nn.Linear(8, width, bias=False)
        nn.init.zeros_(self.write.weight)

    def transfer_from(self, state):
        self.core.load_state_dict(state)
        self.core.requires_grad_(False)

    def read_event(self, x):
        if self.normalized:
            x = F.layer_norm(x, (x.shape[-1],))
        return torch.tanh(self.read(x))

    def step(self, event, state=None):
        _, state = self.core(self.read_event(event[:, None, :]), state)
        return state

    def forward(self, events):
        _, state = self.core(self.read_event(events))
        return self.write(state[0])


class Host:
    def __init__(self, name, local=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.revision = HOSTS[name]
        source = str(local) if local else self.name
        opts = {"local_files_only": True} if local else {"revision": self.revision}
        self.tok = AutoTokenizer.from_pretrained(source, trust_remote_code=False, **opts)
        self.model = AutoModelForCausalLM.from_pretrained(
            source, trust_remote_code=False, use_safetensors=True, torch_dtype=torch.float32,
            attn_implementation="eager", **opts).eval().requires_grad_(False)
        self.block = self.model.model.layers[-1]
        self.width = self.model.config.hidden_size
        self.cache = {}
        choices = [self.tok(s, add_special_tokens=False).input_ids for s in ANSWER]
        if not all(len(s) == 1 for s in choices) or choices[0] == choices[1]:
            raise ValueError("the two answers must be distinct single tokens")
        self.ids = [x[0] for x in choices]
        self.head = self.model.lm_head.weight.detach()[self.ids]
        bias = self.model.lm_head.bias
        self.head_bias = None if bias is None else bias.detach()[self.ids]

    def digest(self):
        h = hashlib.sha256()
        for k, v in self.model.state_dict().items():
            h.update(k.encode() + b"\0")
            h.update(memoryview(v.detach().contiguous().numpy()).cast("B"))
        return h.hexdigest()

    def input(self, text):
        return self.tok(text, return_tensors="pt", add_special_tokens=False)

    @staticmethod
    def value(out):
        return out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def feature(self, text):
        if text not in self.cache:
            captured = []
            def read(_, __, out):
                captured.append(self.value(out)[0, -1].clone())
            hook = self.block.register_forward_hook(read)
            try:
                self.model.model(**self.input(text), use_cache=False)
            finally:
                hook.remove()
            self.cache[text] = captured[0]
        return self.cache[text]

    def choices(self, hidden):
        return F.linear(self.model.model.norm(hidden), self.head, self.head_bias)

    @torch.no_grad()
    def live(self, text, delta=None):
        def write(_, __, out):
            hidden = self.value(out).clone()
            hidden[:, -1, :] += delta
            return (hidden, *out[1:]) if isinstance(out, tuple) else hidden
        handle = self.block.register_forward_hook(write) if delta is not None else None
        try:
            return self.model(**self.input(text), use_cache=False, logits_to_keep=1).logits[0, -1]
        finally:
            if handle is not None:
                handle.remove()


def encode(host, rows):
    fresh = torch.stack([torch.stack([host.feature(t) for t in events]) for events, _, _ in rows])
    queries = torch.stack([host.feature(q) for _, q, _ in rows])
    labels = torch.tensor([y for _, _, y in rows])
    return fresh, queries, labels


def metrics(pred, y):
    correct = pred == y
    return {"correct": int(correct.sum()), "n": len(y),
            "both_correct": int(correct.view(-1, 2).all(1).sum()), "pairs": len(y)//2}


def fit(host, train, test, seed, steps, core=None, freeze=False, normalized=False):
    torch.manual_seed(seed)
    plug = Plug(host.width, normalized)
    if freeze:
        plug.transfer_from(plug.core.state_dict() if core is None else core)
    frozen = [p.detach().clone() for p in plug.core.parameters()] if freeze else None
    opt = torch.optim.AdamW([p for p in plug.parameters() if p.requires_grad], lr=.003 if normalized else .01)
    gen = torch.Generator().manual_seed(seed + 700)
    x, q, y = train
    xx, qq, yy = test
    curve = {}
    for i in range(1, steps + 1):
        ix = torch.randint(len(y), (24,), generator=gen)
        loss = F.cross_entropy(host.choices(q[ix] + plug(x[ix])), y[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in {1, 5, 10, 20, steps}:
            with torch.no_grad():
                curve[str(i)] = metrics(host.choices(qq + plug(xx)).argmax(1), yy)
    if frozen is not None:
        assert all(torch.equal(x, y) for x, y in zip(frozen, plug.core.parameters()))
    return plug, {"seed":seed, "curve":curve,
                  "parameters":sum(p.numel() for p in plug.parameters()),
                  "trainable":sum(p.numel() for p in plug.parameters() if p.requires_grad),
                  "fp32_parameter_bytes":sum(p.numel()*p.element_size() for p in plug.parameters()),
                  "per_episode_hidden_bytes":32}


def audit(host, plug, rows, data):
    xx, qq, yy = data
    with torch.no_grad():
        # Threshold applies only to score arithmetic, never to decisions or removal.
        delta = plug(xx[:8])
        state = None
        for frame in xx[:8].unbind(1):
            state = plug.step(frame, state)
        torch.testing.assert_close(plug.write(state[0]), delta, atol=1e-6, rtol=1e-5)
        expected = host.choices(qq[:8] + delta)
        observed = torch.stack([host.live(rows[i][1], delta[i])[host.ids] for i in range(8)])
        torch.testing.assert_close(observed, expected, atol=5e-5, rtol=1e-5)
        assert torch.equal(observed.argmax(1), expected.argmax(1))
        q = rows[0][1]
        before = host.live(q)
        host.live(q, delta[0])
        assert torch.equal(before, host.live(q)), "disabled output changed"
        reset_delta = plug(xx[:, 1:]) if xx.shape[1] > 1 else torch.zeros_like(qq)
        reset = host.choices(qq + reset_delta).argmax(1)
    return {"live_hook_rows":8, "live_max_abs_error":float((expected-observed).abs().max()),
            "unhooked_logits_exact":True, "streaming_matches_batch":True,
            "cue_removed":metrics(reset, yy)}


def baselines(host, rows, data):
    _, q, y = data
    with torch.no_grad():
        short = host.choices(q).argmax(1)
        full = [host.feature(" ".join((*events, ask))) for events, ask, _ in rows]
        reminder = [host.feature(f"The saved exit is {ANSWER[label].strip()}. {ask}")
                    for _, ask, label in rows]
        return {
            "short_context":metrics(short, y),
            "full_context":metrics(host.choices(torch.stack(full)).argmax(1), y),
            "oracle_reinsert":metrics(host.choices(torch.stack(reminder)).argmax(1), y),
            "one_bit_oracle":metrics(y, y),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--second", action="store_true", help="also test transfer to Qwen")
    p.add_argument("--model-dir", type=Path, help="optional root containing pinned smol/ and qwen/")
    p.add_argument("--cue-write-only", action="store_true", help="controlled run with an explicit cue write signal")
    p.add_argument("--normalize", action="store_true", help="follow-up: normalize inputs and reduce learning rate (explicit cue only)")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.normalize and not a.cue_write_only:
        p.error("--normalize requires --cue-write-only")
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True, exist_ok=True)
    train = make_split("train", 192, 11, a.cue_write_only)
    target_train = make_split("target", 64, 221, a.cue_write_only)
    test_seed = 441 if a.normalize else (321 if a.cue_write_only else 201)
    test = make_split("test", 96, test_seed, a.cue_write_only, a.normalize)
    report = {"torch":str(torch.__version__), "python":platform.python_version(),
              "platform":platform.platform(), "threads":a.threads, "train_rows":192,
              "transfer_training_rows":64, "test_rows":96, "test_seed":test_seed, "normalize":a.normalize,
              "cue_write_only":a.cue_write_only,
              "train_seed":11, "target_train_seed":221, "runs":{}}
    cores = {}
    for name in (["smol", "qwen"] if a.second else ["smol"]):
        print("Loading", name, flush=True)
        host = Host(name, a.model_dir / name if a.model_dir else None)
        digest = host.digest()
        tr, te = encode(host, train if name=="smol" else target_train), encode(host, test)
        if a.cue_write_only:
            tr, te = ((x[:, :1], q, y) for x, q, y in (tr, te))
        if not a.model_dir:
            pin = getattr(host.model.config, "_commit_hash", None)
            assert pin == host.revision, (pin, host.revision)
        else:
            # Revision is the requested reference; record actual local file bytes separately.
            pin = None
        result = {"model":host.name,"requested_revision":host.revision,"loader_revision":pin,
                  "host_tensor_sha256":digest,"baselines":baselines(host,test,te),"arms":{}}
        if a.model_dir:
            with (a.model_dir / name / "model.safetensors").open("rb") as f:
                result["local_model_file_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        arms = (("learned",) if name=="smol" else ("transferred", "frozen_random", "fresh_trainable"))
        for arm in arms:
            result["arms"][arm] = []
            for seed in SEEDS:
                plug, trial = fit(host, tr, te, seed, 80 if name=="smol" else 40,
                                  cores.get(seed) if arm=="transferred" else None,
                                  freeze=arm in ("transferred","frozen_random"), normalized=a.normalize)
                trial.update(audit(host,plug,test,te))
                result["arms"][arm].append(trial)
                if name=="smol":
                    cores[seed] = {k:v.detach().clone() for k,v in plug.core.state_dict().items()}
                if seed == SEEDS[0]:
                    from safetensors.torch import save_file
                    save_file(plug.state_dict(), str(a.out / f"{name}-{arm}.safetensors"))
                print(name,arm,seed,list(trial["curve"].values())[-1], flush=True)
        assert host.digest() == digest, "host tensors changed"
        result["host_unchanged"] = True
        report["runs"][name] = result
        (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        del host
        gc.collect()
    print("Report:", a.out/"report.json")

if __name__ == "__main__":
    main()
