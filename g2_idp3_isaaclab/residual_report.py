"""Summarize paired residual-policy evaluations by disturbance profile."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", type=Path)
    args = p.parse_args()
    outputs = {}
    for file in sorted(args.suite.glob("evaluation/*/*/result.json")):
        profile, controller = file.parts[-3:-1]
        data = json.loads(file.read_text())
        episodes = data["episodes"]
        rows = outputs.setdefault(profile, {})
        comparison_key = [(e["env"], e["scene"]) for e in episodes]
        if sorted(comparison_key) != sorted(rows.setdefault("scenes", comparison_key)):
            raise ValueError(f"Evaluations for {profile} did not use the same scene assignments")
        moved = [episode for episode in episodes if episode["push_shift_m"] is not None
                 and abs(episode["push_shift_m"]) >= .005]
        rows[controller] = {
            "seed": data["seed"],
            "episodes": len(episodes),
            "successes": data["successes"],
            "spills": sum(e["outcome"] == "parts spilled" for e in episodes),
            "mean_peak_lift_m": sum(e["peak_lift_m"] for e in episodes)/len(episodes),
            "video": str(file.parent/"overview.mp4"),
            "push_moved_at_least_5mm": len(moved),
            "successes_after_at_least_5mm_push": sum(e["outcome"] == "success" for e in moved),
        }
    for profile in ("nominal", "full", "forward", "backward"):
        if not {"frozen", "ppo", "ppo_sil"} <= outputs.get(profile, {}).keys():
            raise ValueError(f"Incomplete comparison for {profile}")
        if len({outputs[profile][policy]["seed"] for policy in ("frozen", "ppo", "ppo_sil")}) != 1:
            raise ValueError(f"Mismatched seeds for {profile}")
    result = json.dumps(outputs, indent=2, allow_nan=False)
    (args.suite/"comparison.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
