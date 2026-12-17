"""Check the packaged report structure and adapter artifacts; does not rerun hosts."""
import json
from pathlib import Path
from safetensors import safe_open


def main():
    for folder in map(Path, ("results","controlled","normalized")):
        r = json.loads((folder/"report.json").read_text())
        assert set(r["runs"]) == {"smol", "qwen"}, folder
        for name, host in r["runs"].items():
            assert host["host_unchanged"]
            assert host["baselines"]["short_context"]["correct"] * 2 == r["test_rows"]
            assert host["baselines"]["short_context"]["both_correct"] == 0
            assert set(host["arms"]) == ({"learned"} if name == "smol" else
                                          {"transferred","frozen_random","fresh_trainable"})
            for arm, trials in host["arms"].items():
                assert [t["seed"] for t in trials] == [7,17,37]
                assert all(t["unhooked_logits_exact"] and t["streaming_matches_batch"]
                           and t["live_hook_rows"] == 8 for t in trials)
                with safe_open(folder/f"{name}-{arm}.safetensors", framework="pt") as f:
                    size = sum(f.get_tensor(k).numel()*f.get_tensor(k).element_size() for k in f.keys())
                assert size == trials[0]["fp32_parameter_bytes"]
            if name == "qwen":
                arms = host["arms"]
                assert arms["transferred"][0]["trainable"] == arms["frozen_random"][0]["trainable"]
                assert arms["transferred"][0]["parameters"] == arms["fresh_trainable"][0]["parameters"]
        print(folder, "receipts and checkpoint sizes verified")

if __name__ == "__main__":
    main()
