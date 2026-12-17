"""Single controlled memory demonstration using a saved SONAMIX adapter."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from sonamix import ANSWER, Host, Plug


@torch.no_grad()
def evaluate(host, direction, weights, *, normalized=False, ungated=False, calibrate=False):
    """Return the original demo's forced choices and the two scored logits."""
    if not calibrate:
        plug = Plug(host.width, normalized).eval()
        plug.load_state_dict(load_file(weights))
    prompt = "Which exit is correct, left or right? Answer:"
    events = (f"The guide reserved the {direction} passage.", "Rain hits glass.",
              "A cart rolls past.", "A bell chimes.", "The hall grows dim.")
    if not ungated:
        cue = "The control slip names this branch:" if normalized else "The dispatch card reads"
        events = (f"{cue} {direction}", *events[1:])
    if calibrate:
        # An explicit bit drives the calibrated two-token residual.
        bit = int(direction == "right")
        x = host.feature(prompt)
        axis = ((host.head[1] - host.head[0]) * host.model.model.norm.weight).clone()
        axis = axis / axis.norm()
        delta = axis * (abs(x.dot(axis)) + 2 * x.norm()) * (2 * bit - 1)
    else:
        state = None
        for event in (events if ungated else events[:1]):
            state = plug.step(host.feature(event)[None, :], state)
        delta = plug.write(state[0])[0]
    scores_off = host.live(prompt)
    scores_on = host.live(prompt, delta)
    assert torch.equal(scores_off, host.live(prompt))
    off, on = (logits[host.ids] for logits in (scores_off, scores_on))
    choice = ANSWER[on.argmax()].strip()
    if calibrate:
        assert choice == direction
    return {"events": events, "prompt": prompt, "expected": direction,
            "off": ANSWER[off.argmax()].strip(), "on": choice,
            "logits_off": off.tolist(), "logits_on": on.tolist(),
            "unhooked_logits_exact": True}


def packaged_weights(root, host, folder):
    name = "smol-learned" if host == "smol" else "qwen-transferred"
    return root / folder / f"{name}.safetensors"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", choices=["smol", "qwen"], default="smol")
    p.add_argument("--direction", choices=["left", "right"], default="right")
    p.add_argument("--calibrate", action="store_true", help="verify the hook with an explicit one-bit rule, not a learned adapter")
    p.add_argument("--normalized", action="store_true", help="use the normalized follow-up adapter")
    p.add_argument("--ungated", action="store_true", help="use the harder all-events adapter")
    p.add_argument("--weights", type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.ungated and a.normalized:
        p.error("--ungated and --normalized are mutually exclusive")
    torch.set_num_threads(a.threads)
    host = Host(a.host, a.model_dir / a.host if a.model_dir else None)
    folder = "results" if a.ungated else "normalized" if a.normalized else "controlled"
    weights = a.weights or packaged_weights(Path("."), a.host, folder)
    demo = evaluate(host, a.direction, weights, normalized=a.normalized, ungated=a.ungated,
                    calibrate=a.calibrate)
    print("Earlier cue:", demo["events"][0])
    print("Current prompt (no cue):", demo["prompt"])
    print("Expected:", demo["expected"])
    print("Write mode:", "one-bit calibration, not learned" if a.calibrate else
          ("all events" if a.ungated else "explicit cue only"))
    print("Adapter off:", demo["off"])
    print("Adapter on: ", demo["on"])

if __name__ == "__main__":
    main()
