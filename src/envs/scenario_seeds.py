
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[2]
def load_scenario_manifest(path):
    return json.loads(
        (root / path).read_text(encoding="utf-8")
    )

def get_seed_range(manifest, partition):
    entry = manifest[partition]

    start = entry["seed_start"]
    stop = entry["seed_stop_exclusive"]

    if not 0 <= start < stop <= 2**32:
        raise ValueError(
            f"Invalid seed range for {partition}"
        )

    return range(start, stop)

def sample_episode_seed(manifest, partition, rng):
    seeds = get_seed_range(manifest, partition)

    return int(
        rng.integers(seeds.start, seeds.stop)
    )

def validate_episode_seed(manifest, partition, seed):
    seeds = get_seed_range(manifest, partition)

    if seed not in seeds:
        raise ValueError(
            f"Episode seed {seed} is not permitted "
            f"in partition {partition}"
        )

def derive_component_seeds(episode_seed):
    sequence = np.random.SeedSequence(episode_seed)

    return {
        name: int(child.generate_state(1)[0])
        for name, child in zip(
            ["patient", "sensor", "scenario"],
            sequence.spawn(3)
        )
    }

