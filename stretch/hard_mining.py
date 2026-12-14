"""ST2: Compare hard-mining 50% vs random 50% at the same budget."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from lib import io  # pylint: disable=wrong-import-position  # Needs repo root.
from lib import model  # pylint: disable=wrong-import-position  # Needs repo root.
from starter import audit  # pylint: disable=wrong-import-position  # Needs repo root.
from starter import curation  # pylint: disable=wrong-import-position  # Needs repo root.
from starter import label_trust  # pylint: disable=wrong-import-position  # Needs repo root.
from starter import mixing  # pylint: disable=wrong-import-position  # Needs repo root.
from starter import sim_adapt  # pylint: disable=wrong-import-position  # Needs repo root.

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)


def _sweep_curve(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    sl_va: np.ndarray,
    synth_x: np.ndarray,
    synth_y: np.ndarray,
) -> list[dict]:
    """Evaluate same-budget mixing curve across ALPHAS."""
    rows = []
    for alpha in ALPHAS:
        xm, ym, wm = mixing.make_same_budget_mix(
            x_tr, y_tr, synth_x, synth_y, alpha
        )
        head = model.train_detector_head(xm, ym, wm)
        metrics = audit.slice_metrics(y_va, head.predict_proba(x_va), sl_va)
        rows.append({
            "alpha": alpha,
            "night_rain_recall": metrics["per_slice"]["night_rain"]["recall"],
            "day_clear_f1": metrics["per_slice"]["day_clear"]["f1"],
        })
    return rows


def main() -> None:
    """Run ST2 hard-mining vs random 50% comparison and save plot."""
    plt.switch_backend("Agg")
    pack = io.load_pack(LAB_DIR / "data" / "my_data")
    real_data = pack.real
    gen_data = pack.gen
    sim_data = pack.sim
    hv = real_data["honest_val_mask"].astype(bool)
    x_tr, y_tr = real_data["emb"][~hv], real_data["label"][~hv]
    x_va, y_va = real_data["emb"][hv], real_data["label"][hv]
    sl_va = real_data["slice_id"][hv]

    keep_trust, _ = label_trust.filter_label_trust(gen_data)
    keep_cur, _ = curation.dedup_and_decontaminate(
        gen_data["emb"], keep_trust, x_va
    )
    clean_sim_x, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(
        sim_data["emb"], sim_data["label"], max_abs=20.0
    )
    gap_stats = sim_adapt.estimate_real_gap(
        clean_sim_x, real_data["unlabeled_night_rain_emb"]
    )
    sim_dr = sim_adapt.apply_targeted_dr(clean_sim_x, gap_stats, seed=12)

    cur_x = np.vstack([gen_data["emb"][keep_cur], sim_dr])
    cur_y = np.concatenate([gen_data["label"][keep_cur], clean_sim_y])

    head_v1 = model.train_detector_head(x_tr, y_tr)
    v1_probs = head_v1.predict_proba(cur_x)
    half_k = len(cur_y) // 2
    hard_mask = curation.select_informative_budget(
        cur_y,
        v1_probs,
        np.ones(len(cur_y), dtype=bool),
        budget_k=half_k,
        min_class_ratio=0.40,
    )
    hard_curve = _sweep_curve(
        x_tr, y_tr, x_va, y_va, sl_va, cur_x[hard_mask], cur_y[hard_mask]
    )
    full_curve = _sweep_curve(x_tr, y_tr, x_va, y_va, sl_va, cur_x, cur_y)

    rand_nr_runs = []
    rand_dc_runs = []
    for seed_val in range(5):
        rng = np.random.default_rng(100 + seed_val)
        idx = rng.choice(len(cur_y), size=half_k, replace=False)
        curve = _sweep_curve(
            x_tr, y_tr, x_va, y_va, sl_va, cur_x[idx], cur_y[idx]
        )
        rand_nr_runs.append([row["night_rain_recall"] for row in curve])
        rand_dc_runs.append([row["day_clear_f1"] for row in curve])

    rand_nr_mean = np.mean(rand_nr_runs, axis=0)
    rand_dc_mean = np.mean(rand_dc_runs, axis=0)

    print("=== ST2: Hard-Mining 50% vs Random 50% ===")
    print(f"Total clean synth={len(cur_y)}, 50% subset={half_k}")
    print(
        "alpha | Hard50 NR | Rand50 NR | Full NR | Hard50 DC_F1 | Rand50 DC_F1"
    )
    for idx, alpha in enumerate(ALPHAS):
        h_nr = hard_curve[idx]["night_rain_recall"]
        r_nr = float(rand_nr_mean[idx])
        f_nr = full_curve[idx]["night_rain_recall"]
        h_dc = hard_curve[idx]["day_clear_f1"]
        r_dc = float(rand_dc_mean[idx])
        print(
            f"{alpha:5.2f} | {h_nr:9.4f} | {r_nr:9.4f} | {f_nr:7.4f} | "
            f"{h_dc:12.4f} | {r_dc:12.4f}"
        )

    fig, axis = plt.subplots(figsize=(7.5, 4.5), dpi=140)
    axis.plot(
        ALPHAS,
        [row["night_rain_recall"] for row in hard_curve],
        marker="o",
        label="Hard-mining 50% (night_rain recall)",
    )
    axis.plot(
        ALPHAS,
        rand_nr_mean,
        marker="s",
        linestyle="--",
        label="Random 50% mean (night_rain recall)",
    )
    axis.plot(
        ALPHAS,
        [row["night_rain_recall"] for row in full_curve],
        marker="^",
        linestyle=":",
        label="Full 100% clean synth (night_rain recall)",
    )
    axis.set_xlabel("Mixing ratio alpha")
    axis.set_ylabel("Night Rain Recall (honest_val)")
    axis.set_title("ST2: Hard-Mining 50% vs Random 50% at Same Budget")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="lower right")
    fig.tight_layout()
    out_path = LAB_DIR / "stretch" / "fig_stretch_st2_hard_mining.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()
