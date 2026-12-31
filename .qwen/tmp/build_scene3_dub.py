import csv
import shutil
from pathlib import Path

root = Path(".")
src = root / "results/translation/scene3_fair_sent.csv"
gold = {r["line_id"]: r for r in csv.DictReader(open(root / "results/translation/scene3_gold_ru.csv", encoding="utf-8-sig"))}
refs = {r["character"]: r for r in csv.DictReader(open(root / "results/tts_eval/refs.csv", encoding="utf-8-sig"))}

fixes = {
    "scene3_L009": "Глядите-ка, любимый осёл всего города, Томас Бёрк.",
    "scene3_L018": "и пошёл ты, если думаешь, что я поверю этим двоим.",
    "scene3_L027": "Просто знайте:",
    "scene3_L035": "Смотря какие пробки.",
    "scene3_L075": gold["scene3_L075"]["ru_gold"],
    "scene3_L080": "А",
    "scene3_L082": "людей Маркано,",
    "scene3_L083": "капо и лейтенантов, это было частью плана.",
}

out = root / "results/scene3_dub"
out.mkdir(parents=True, exist_ok=True)
rows = []
for r in csv.DictReader(open(src, encoding="utf-8-sig")):
    lid = r["line_id"]
    text = fixes.get(lid, r["ru"])
    rows.append({
        "line_id": lid,
        "start": r["start"],
        "end": r["end"],
        "character": r["character"],
        "en": r["en"],
        "text_ru": text,
        "orig_seconds": f"{float(r['end']) - float(r['start']):.2f}",
        "ref_wav": refs[r["character"]]["ref_wav"],
        "text_source": "manual_gold_fix" if lid in fixes else "gemma-4-26b-a4b-it",
    })
with open(out / "lines.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
shutil.copy(root / "results/tts_eval/refs.csv", out / "refs.csv")
shutil.copy(root / "results/tts_eval/stress_dictionary.json", out / "stress_dictionary.json")
shutil.copytree(root / "results/tts_eval/refs_clean", out / "refs_clean", dirs_exist_ok=True)
print(f"{len(rows)} lines, {len(fixes)} manual fixes -> {out / 'lines.csv'}")
