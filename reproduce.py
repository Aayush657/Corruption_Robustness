"""One command: regenerate the main result table, every other table and every figure from the
saved per-image predictions. No GPU, no images and no model weights are needed.

    python reproduce.py

Steps: (1) check every prediction file against predictions/MANIFEST.sha256, (2) run the analysis
(results/tables/*.csv, results/summary.json), (3) draw the figures (results/graphs/*.png),
(4) print the main result table.
"""
import gzip
import hashlib

from src.analysis import run_analysis
from src.common import load_config, path, prediction_file
from src.visualisation import make_figures


def check_manifest(pred_dir):
    """testing.md check 16: predictions are exactly the files that were produced."""
    lines = (pred_dir / "MANIFEST.sha256").read_text().split("\n")
    for line in filter(None, lines):
        digest, name = line.split("  ")
        file = prediction_file(pred_dir, name)
        data = gzip.decompress(file.read_bytes()) if file.suffix == ".gz" else file.read_bytes()
        actual = hashlib.sha256(data).hexdigest()  # the gzip copy must hold exactly the original bytes
        assert actual == digest, f"{name}: checksum does not match the manifest"
    print(f"checksums OK for {len(list(filter(None, lines)))} prediction files")


def print_settings(cfg):
    """Seeds and fixed settings go into the log, so every run records what it used."""
    import platform
    import numpy, pandas
    a, s = cfg["analysis"], cfg["subset"]
    print(f"python {platform.python_version()}, numpy {numpy.__version__}, pandas {pandas.__version__}")
    print(f"seeds: subset_seed={s['seed']} (10 images/class, fixed before evaluation), "
          f"bootstrap_seed={a['bootstrap_seed']}")
    print(f"bootstrap_samples={a['bootstrap_samples']}, alpha={a['alpha']}, "
          f"inference precision={cfg['inference']['precision']}, batch_size={cfg['inference']['batch_size']}")


def main(cfg=None):
    import time
    t0 = time.time()
    cfg = cfg or load_config()
    print_settings(cfg)
    check_manifest(path(cfg, "predictions_dir"))
    main_table, summary = run_analysis(cfg)
    make_figures(cfg)
    print("\nMain result table (top-1 accuracy %, 95% bootstrap intervals; mCE6 over our 6 corruptions on the "
          "10,000-image subset, NOT comparable to published mCE):")
    print(main_table.to_string(index=False))
    print("\nHypotheses:", {h: summary[h]["verdict"] for h in ("H1", "H2", "H3")})
    print(f"reproduce.py finished in {time.time() - t0:.0f} s")
    return main_table, summary


if __name__ == "__main__":
    main()
