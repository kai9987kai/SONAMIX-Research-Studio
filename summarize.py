"""Compact view of the provided or regenerated SONAMIX reports."""
import argparse
import json
from pathlib import Path


def write_ignore_summary(report):
    def pair_score(stats):
        return f"{stats['both_correct']}/{stats['pairs']}"

    for name, run in report["runs"].items():
        print(" ", name, "(complete pairs)")
        for split, baselines in run["baselines"].items():
            print(f"    {split}")
            for label, stats in baselines.items():
                print(f"      {label}: {pair_score(stats)}")
            for arm, trials in run["arms"].items():
                scores = ", ".join(f"{trial['seed']}={pair_score(trial[split]['memory'])}"
                                   for trial in trials)
                print(f"      {arm}: {scores}")
            ablation = ", ".join(f"{trial['seed']}={pair_score(trial[split]['forced_write'])}"
                                 for trial in run["arms"]["selective"])
            print(f"      selective with gate disabled: {ablation}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="*", type=Path,
                        default=[Path(d) / "report.json" for d in ("results","controlled","normalized")])
    for path in parser.parse_args().reports:
        print(path)
        report = json.loads(path.read_text(encoding="utf-8"))
        if "protocol" in report and "stream_seeds" in report["protocol"]:
            write_ignore_summary(report)
            continue
        for name, r in report["runs"].items():
            print(" ", name)
            for key, stats in r["baselines"].items():
                print(f"    {key}: {stats['correct']}/{stats['n']}")
            for arm, trials in r["arms"].items():
                print(f"    {arm}: " + ", ".join(
                    f"{t['curve'][str(max(map(int, t['curve'])))]['correct']}/{report['test_rows']}"
                    for t in trials))

if __name__ == "__main__":
    main()
