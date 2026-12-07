import json
import random
from pathlib import Path

root = Path(__file__).resolve().parents[1]
split_seed = 70077
rng = random.Random(split_seed)
adults = [f"adult#{i:03d}" for i in range(1, 11)]
adolescents = [f"adolescent#{i:03d}" for i in range(1, 11)]
children = [f"child#{i:03d}" for i in range(1, 11)]
development_patient = "adult#001"

remaining_adults = [
    patient for patient in adults
    if patient != development_patient]

rng.shuffle(remaining_adults)
manifest = {
    "split_seed": split_seed,
    "development_patient": development_patient,
    "train": sorted([development_patient] + remaining_adults[:5]),
    "validation": sorted(remaining_adults[5:7]),
    "test": {
        "adult": sorted(remaining_adults[7:]),
        "adolescent": adolescents,
        "child": children
    }
}

output = root / "manifests" / "patient_splits.json"
with output.open("x", encoding="utf-8") as file:
    json.dump(manifest, file, indent=2)

print(json.dumps(manifest, indent=2))
print("\nSaved:", output)