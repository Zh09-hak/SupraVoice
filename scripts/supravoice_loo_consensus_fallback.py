from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

UNASSIGNED = "UNASSIGNED"
SOURCES = ["3D_Speaker", "CAM++_VoxCeleb", "ECAPA_3D_Speaker", "ERes2Net_VoxCeleb", "UMAP_Leaf", "NeMo_Streaming"]

def main():
    parser = argparse.ArgumentParser(description="Leave-one-out multi-model consensus fallback for NeMo Offline abstentions.")
    parser.add_argument("--matrix", type=Path, default=Path("results/diarization_benchmark/per_utterance_predictions.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/diarization_benchmark"))
    parser.add_argument("--minimum-calibration-rows", type=int, default=3)
    parser.add_argument("--minimum-mapping-support", type=float, default=0.80)
    parser.add_argument("--minimum-mapping-margin", type=float, default=0.50)
    parser.add_argument("--minimum-utterance-overlap", type=float, default=0.70)
    parser.add_argument("--maximum-second-overlap", type=float, default=0.15)
    parser.add_argument("--minimum-votes", type=int, default=3)
    args = parser.parse_args()
    with args.matrix.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Prediction matrix is empty.")
    required = {"utterance_id", "character_id", "NeMo_Offline_speaker"}
    for source in SOURCES:
        required.update({f"{source}_speaker", f"{source}_top_overlap", f"{source}_second_overlap", f"{source}_ambiguous"})
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    predictions = [row["NeMo_Offline_speaker"] for row in rows]
    decisions = []
    for index, row in enumerate(rows):
        if predictions[index] != UNASSIGNED:
            continue
        votes = defaultdict(list)
        for source in SOURCES:
            label = row[f"{source}_speaker"]
            if label == UNASSIGNED or row[f"{source}_ambiguous"].strip().lower() in {"true", "1", "yes"}:
                continue
            overlap = float(row[f"{source}_top_overlap"])
            second = float(row[f"{source}_second_overlap"])
            if overlap < args.minimum_utterance_overlap or second >= args.maximum_second_overlap:
                continue
            counts = defaultdict(int)
            total = 0
            for j, other in enumerate(rows):
                if j == index:
                    continue
                if other[f"{source}_speaker"] == label and other["NeMo_Offline_speaker"] != UNASSIGNED:
                    counts[other["NeMo_Offline_speaker"]] += 1
                    total += 1
            ranked = sorted(counts.items(), key=lambda x: x[1], reverse=True)
            top = ranked[0] if ranked else ("", 0)
            runner = ranked[1][1] if len(ranked) > 1 else 0
            support = top[1] / total if total else 0
            margin = (top[1] - runner) / total if total else 0
            if total >= args.minimum_calibration_rows and support >= args.minimum_mapping_support and margin >= args.minimum_mapping_margin:
                votes[top[0]].append({"model": source, "cluster": label, "overlap": round(overlap,4), "mapping_support": round(support,4), "mapping_margin": round(margin,4), "calibration_rows": total})
        ranked_votes = sorted(votes.items(), key=lambda x: len(x[1]), reverse=True)
        winner = ranked_votes[0] if ranked_votes else ("", [])
        runner = ranked_votes[1] if len(ranked_votes) > 1 else ("", [])
        accepted = len(winner[1]) >= args.minimum_votes and len(winner[1]) > len(runner[1])
        if accepted:
            predictions[index] = winner[0]
        decisions.append({"utterance_id": row["utterance_id"], "vote_counts": {k:len(v) for k,v in votes.items()}, "winner": winner[0], "winner_votes":len(winner[1]), "runner_up":runner[0], "runner_up_votes":len(runner[1]), "accepted":accepted, "accepted_cluster":winner[0] if accepted else UNASSIGNED, "supporting_models":winner[1] if accepted else []})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {"reference_utterances":len(rows), "base_assigned":sum(r["NeMo_Offline_speaker"] != UNASSIGNED for r in rows), "assigned":sum(p != UNASSIGNED for p in predictions), "fallbacks":sum(x["accepted"] for x in decisions), "decisions":decisions, "diagnostic_only":True, "warning":"Single-scene LOO diagnostic; model outputs are correlated. Validate on additional scenes with held-out mapping/calibration."}
    (args.output_dir / "loo_consensus_repro_run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output_dir / "loo_consensus_repro_fallbacks.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["utterance_id","accepted_cluster","winner_votes","supporting_models"]
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for row in decisions:
            if row["accepted"]:
                writer.writerow({"utterance_id":row["utterance_id"],"accepted_cluster":row["accepted_cluster"],"winner_votes":row["winner_votes"],"supporting_models":";".join(x["model"] for x in row["supporting_models"])})
    print(f"Assigned {result['assigned']}/{len(rows)}; fallbacks={result['fallbacks']}")

if __name__ == "__main__":
    main()
