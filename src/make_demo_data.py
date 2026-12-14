"""Generate synthetic manufacturing data for a non-sensitive pipeline smoke test."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import load_config, resolve_path


def main(config_path: str = "configs/demo.json") -> None:
    """Create a reproducible synthetic classification dataset."""
    config = load_config(config_path)
    output_path = resolve_path(config["input_csv"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(config.get("random_seed", 42)))
    row_count = 300
    temperature = rng.normal(72, 8, row_count)
    vibration = np.clip(rng.normal(3.2, 1.0, row_count), 0.2, None)
    pressure = rng.normal(120, 15, row_count)
    material = rng.choice(["A", "B", "C"], row_count, p=[0.5, 0.3, 0.2])
    shift = rng.choice(["day", "night"], row_count, p=[0.6, 0.4])

    latent_risk = (
        0.065 * (temperature - 72)
        + 0.75 * (vibration - 3.2)
        - 0.018 * (pressure - 120)
        + np.where(material == "C", 0.55, 0.0)
        + np.where(shift == "night", 0.22, 0.0)
        + rng.normal(0, 0.65, row_count)
    )
    defect_probability = 1.0 / (1.0 + np.exp(-latent_risk))
    defect = (rng.random(row_count) < defect_probability).astype(int)

    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=row_count, freq="h"),
            "machine_id": [f"M{index:03d}" for index in rng.integers(1, 21, row_count)],
            "temperature": temperature.round(3),
            "vibration": vibration.round(3),
            "pressure": pressure.round(3),
            "material": material,
            "shift": shift,
            "defect": defect,
        }
    )
    data.to_csv(output_path, index=False)
    print(f"Wrote synthetic demo dataset: {output_path}")


if __name__ == "__main__":
    main()

