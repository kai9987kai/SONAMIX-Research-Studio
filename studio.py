"""Local SONAMIX browser studio for benchmark reports and live frozen-host runs."""

import argparse
import gc
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit
import webbrowser

import torch

import demo
from sonamix import HOSTS, SEEDS, Host
from write_ignore import (KEYS, PAIR_COUNTS, SPLITS, STREAM_SEEDS, VALUES, HookAudit,
                          episode_hash, extend_episodes, file_hash, make_episodes, restore)


ROOT = Path(__file__).resolve().parent
REPORTS = {
    "write-ignore": "Selective memory",
    "results": "All events",
    "controlled": "Controlled cue",
    "normalized": "Normalized cue",
}
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/favicon.ico": ("mark.png", "image/png"),
    "/studio.css": ("studio.css", "text/css; charset=utf-8"),
    "/studio.js": ("studio.js", "text/javascript; charset=utf-8"),
}


class InputError(ValueError):
    pass


def option(data, name, choices):
    value = data.get(name)
    if type(value) not in (str, int) or value not in choices:
        raise InputError(f"Choose a valid {name}.")
    return value


def whole_number(value, label):
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) < 8:
        return int(value)
    raise InputError(f"{label} must be a whole number.")


def event_dict(event):
    return {"text": event.text, "key": KEYS[event.key], "signed": event.signed,
            "direction": VALUES[event.value]}


@torch.no_grad()
def memory_frames(host, model, episode, *, force_write=False, skip=None):
    """Stream a pair member from a fresh state. Skip uses a 1-based event index."""
    state = torch.zeros((1, len(KEYS)))
    frames = []
    for index, event in enumerate(episode.events, start=1):
        decoded = model.decode(host.feature(event.text)[None, :])
        _, keys, gate, value = decoded
        address = int(keys.argmax())
        direction = int(value.item() >= 0)
        signed = gate.item() >= 0
        action = "skip" if skip == index else "write" if signed or force_write else "ignore"
        if action != "skip":
            state = model.step(decoded, state, force_write=force_write)
        frames.append({"action": action, "key": KEYS[address], "direction": VALUES[direction],
                       "gate_logit": float(gate.item()), "slots": state[0].tolist()})
    bit = int(model.recall(state, torch.tensor([episode.key])).item() >= 0)
    return frames, bit


class Studio:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.reports = {key: json.loads((ROOT / key / "report.json").read_text(encoding="utf-8"))
                        for key in REPORTS}
        self.rows = {"heldout": make_episodes("heldout", PAIR_COUNTS["heldout"], STREAM_SEEDS["heldout"])}
        self.rows["stress"] = extend_episodes(self.rows["heldout"], STREAM_SEEDS["stress"])
        self.lock = Lock()
        self.host = None
        self.host_name = None
        self.digest = None

    def config(self):
        return {
            "name": "SONAMIX Studio",
            "hosts": [{"id": "smol", "label": "SmolLM2 135M"}, {"id": "qwen", "label": "Qwen 2.5 0.5B"}],
            "keys": KEYS, "seeds": SEEDS,
            "splits": {name: {"pairs": len(rows) // 2, "events": len(rows[0].events)}
                       for name, rows in self.rows.items()},
            "reports": REPORTS,
        }

    def select_pair(self, data):
        host = option(data, "host", HOSTS)
        split = option(data, "split", SPLITS)
        seed = option({"seed": whole_number(data.get("seed"), "Seed")}, "seed", SEEDS)
        pair = whole_number(data.get("pair"), "Pair")
        if not 1 <= pair <= len(self.rows[split]) // 2:
            raise InputError(f"Pair must be between 1 and {len(self.rows[split]) // 2}.")
        return host, split, seed, pair

    def trial(self, host, seed):
        run = self.reports["write-ignore"]["runs"][host]
        return next(trial for trial in run["arms"]["selective"] if trial["seed"] == seed)

    def pair_info(self, host, split, seed, pair):
        offset = (pair - 1) * 2
        rows = self.rows[split][offset:offset + 2]
        trial = self.trial(host, seed)[split]
        saved = self.reports["write-ignore"]["runs"][host]["baselines"][split]
        memory, forced = (trial[name]["decisions"][offset:offset + 2]
                          for name in ("memory", "forced_write"))
        return {
            "host": host, "split": split, "seed": seed, "pair": pair, "query": rows[0].query,
            "query_key": KEYS[rows[0].key],
            "change_step": next(i for i, (a, b) in enumerate(zip(rows[0].events, rows[1].events), 1)
                                if a != b),
            "episodes": [{"expected": VALUES[row.value], "events": [event_dict(e) for e in row.events]}
                         for row in rows],
            "saved": {"selective": [VALUES[int(bit)] for bit in memory],
                      "forced": [VALUES[int(bit)] for bit in forced]},
            "summary": {name: {"correct": scores["both_correct"], "pairs": scores["pairs"]}
                        for name, scores in (("selective", trial["memory"]), ("forced", trial["forced_write"]),
                                             ("explicit", saved["explicit_signed"]))},
        }

    def load_host(self, name):
        """Call under the live-run lock. Retain one frozen host between requests."""
        if self.host_name != name:
            self.host = None
            self.host_name = None
            self.digest = None
            gc.collect()
            host = Host(name, self.model_dir / name if self.model_dir else None)
            digest = host.digest()
            reference = self.reports["write-ignore"]["runs"][name]["host_tensor_sha256"]
            if digest != reference:
                raise ValueError(f"The loaded {name} host differs from the packaged tensor digest.")
            self.host, self.host_name, self.digest = host, name, digest
        return self.host

    def trace(self, data):
        name, split, seed, pair = self.select_pair(data)
        offset = (pair - 1) * 2
        rows = self.rows[split][offset:offset + 2]
        skip = data.get("skip")
        if skip is not None:
            skip = whole_number(skip, "Event")
            if not 1 <= skip <= len(rows[0].events):
                raise InputError("Choose an event in the selected stream.")
        info = self.pair_info(name, split, seed, pair)
        report = self.reports["write-ignore"]
        episode_digest = episode_hash(self.rows[split])
        if episode_digest != report["protocol"]["splits"][split]["sha256"]:
            raise ValueError("The generated split differs from the packaged receipt.")
        trial = self.trial(name, seed)
        checkpoint = ROOT / "write-ignore" / f"{name}-selective-{seed}.safetensors"
        with self.lock:
            host = self.load_host(name)
            model = restore(host.width, "selective", checkpoint, trial["checkpoint_sha256"])
            hook = HookAudit(host, rows)
            off, on, error = hook.readouts[rows[0].query]
            modes = {"selective": (False, None), "forced": (True, None)}
            if skip is not None:
                modes["intervention"] = (False, skip)
            traces = {}
            for mode, (force, omitted) in modes.items():
                runs = []
                for row in rows:
                    frames, bit = memory_frames(host, model, row, force_write=force, skip=omitted)
                    runs.append({"frames": frames, "recalled": VALUES[bit],
                                 "off": VALUES[off], "on": VALUES[on[bit]]})
                if mode in info["saved"] and [run["on"] for run in runs] != info["saved"][mode]:
                    raise ValueError(f"The {mode} live trace differs from the saved decisions.")
                traces[mode] = runs
            if host.digest() != self.digest:
                raise RuntimeError("Host tensors changed during the live trace.")
            return {**info, "skip": skip, "traces": traces,
                    "audit": {"host_sha256": self.digest, "checkpoint_sha256": trial["checkpoint_sha256"],
                              "split_sha256": episode_digest, "unhooked_logits_exact": True,
                              "max_abs_logit_error": error, "saved_decisions_match": True}}

    def classic(self, data):
        name = option(data, "host", HOSTS)
        folder = option(data, "protocol", ("results", "controlled", "normalized", "calibrate"))
        direction = option(data, "direction", VALUES)
        weights = demo.packaged_weights(ROOT, name, folder) if folder != "calibrate" else None
        with self.lock:
            host = self.load_host(name)
            result = demo.evaluate(host, direction, weights, normalized=folder == "normalized",
                                   ungated=folder == "results", calibrate=folder == "calibrate")
            if host.digest() != self.digest:
                raise RuntimeError("Host tensors changed during the classic demo.")
            return {**result, "host": name, "protocol": folder, "host_sha256": self.digest,
                    "checkpoint_sha256": file_hash(weights) if weights else None}


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, ctype):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def json(self, value, status=HTTPStatus.OK):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send(status, body, "application/json; charset=utf-8")

    def dispatch(self, post=False):
        port = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self.json({"error": "Use the local Studio address."}, HTTPStatus.FORBIDDEN)
            return
        studio = self.server.studio
        url = urlsplit(self.path)
        if post:
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers['Host']}":
                self.json({"error": "Run requests from the local Studio."}, HTTPStatus.FORBIDDEN)
                return
            routes = {"/api/trace": studio.trace, "/api/classic": studio.classic}
            if url.path in routes:
                if self.headers.get_content_type() != "application/json":
                    raise InputError("Send an application/json request.")
                size = whole_number(self.headers.get("Content-Length"), "Request length")
                if not 1 <= size <= 2048:
                    raise InputError("Invalid live-run request size.")
                try:
                    data = json.loads(self.rfile.read(size))
                except (UnicodeError, json.JSONDecodeError) as exc:
                    raise InputError("Invalid JSON request.") from exc
                if not isinstance(data, dict):
                    raise InputError("Send a JSON object.")
                self.json(routes[url.path](data))
                return
        elif url.path in STATIC:
            file, ctype = STATIC[url.path]
            self.send(HTTPStatus.OK, (ROOT / "web" / file).read_bytes(), ctype)
            return
        elif url.path == "/api/config":
            self.json(studio.config())
            return
        elif url.path == "/api/pair":
            fields = {key: values[-1] for key, values in parse_qs(url.query).items()}
            self.json(studio.pair_info(*studio.select_pair(fields)))
            return
        elif url.path.startswith("/api/reports/"):
            name = url.path.rsplit("/", 1)[-1]
            if name in REPORTS:
                self.json(studio.reports[name])
                return
        self.json({"error": "Page not found."}, HTTPStatus.NOT_FOUND)

    def handle_request(self, post=False):
        try:
            self.dispatch(post)
        except InputError as exc:
            self.json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (OSError, RuntimeError, ValueError, AssertionError) as exc:
            self.log_error("%s: %s", type(exc).__name__, exc)
            message = str(exc) or "The model audit did not pass."
            self.json({"error": message}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_GET(self):
        self.handle_request()

    def do_POST(self):
        self.handle_request(post=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--model-dir", type=Path, help="offline root with pinned smol/ and qwen/ snapshots")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--open", action="store_true", help="open the local Studio in your default browser")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.studio = Studio(args.model_dir)
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"SONAMIX Studio listening at {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
