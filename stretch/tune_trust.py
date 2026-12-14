"""ST1: Tune Label Trust thresholds on the 60-sample human audit subset."""
from __future__ import annotations

from pathlib import Path
import sys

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
MAX_DAY_DROP = 0.04


def _eval_cp5_with_thresholds(
    pack: io.DataPack,
    min_iou: float,
    min_score: float,
) -> dict:
    """Run CP2-CP5 pipeline with specified Label Trust thresholds."""
    real_data = pack.real
    gen_data = pack.gen
    sim_data = pack.sim
    hv = real_data["honest_val_mask"].astype(bool)
    x_tr, y_tr = real_data["emb"][~hv], real_data["label"][~hv]
    x_va, y_va = real_data["emb"][hv], real_data["label"][hv]
    sl_va = real_data["slice_id"][hv]

    keep_trust, rep = label_trust.filter_label_trust(
        gen_data, min_iou=min_iou, min_score=min_score, max_ghosts=0
    )
    audit_q = label_trust.audit_filter_quality(
        keep_trust, gen_data["audit_mask"], gen_data["audit_is_clean"]
    )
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

    sweep = []
    for alpha in ALPHAS:
        xm, ym, wm = mixing.make_same_budget_mix(
            x_tr, y_tr, cur_x, cur_y, alpha
        )
        head = model.train_detector_head(xm, ym, wm)
        metrics = audit.slice_metrics(y_va, head.predict_proba(x_va), sl_va)
        sweep.append({
            "alpha": alpha,
            "night_rain_recall": metrics["per_slice"]["night_rain"]["recall"],
            "day_clear_recall": metrics["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": metrics["per_slice"]["day_clear"]["f1"],
        })

    choice = mixing.select_mix_ratio(sweep, max_day_drop=MAX_DAY_DROP)
    return {
        "min_iou": min_iou,
        "min_score": min_score,
        "kept_trust": rep["kept"],
        "kept_curated": int(np.sum(keep_cur)),
        "clean_precision_kept": audit_q["clean_precision_kept"],
        "dirty_rejection_recall": audit_q["dirty_rejection_recall"],
        "selected_alpha": choice["selected_alpha"],
        "night_rain_recall": choice["selected_night_rain_recall"],
        "day_clear_f1": choice["selected_day_clear_f1"],
    }


def _format_row(label: str, res: dict) -> str:
    """Format one threshold configuration summary line."""
    iou = res["min_iou"]
    score = res["min_score"]
    kept_t = res["kept_trust"]
    kept_c = res["kept_curated"]
    prec = res["clean_precision_kept"]
    alpha = res["selected_alpha"]
    nr_rec = res["night_rain_recall"]
    dc_f1 = res["day_clear_f1"]
    return (
        f"{label} (iou={iou:.2f}, score={score:.2f}): "
        f"kept_trust={kept_t}, kept_cur={kept_c}, prec={prec:.4f}, "
        f"alpha*={alpha:.2f}, NR_recall={nr_rec:.4f}, DC_F1={dc_f1:.4f}"
    )


def main() -> None:
    """Grid-search (min_iou, min_score) and compare CP5 against default."""
    pack = io.load_pack(LAB_DIR / "data" / "my_data")
    gen_data = pack.gen
    audit_mask = gen_data["audit_mask"]
    audit_clean = gen_data["audit_is_clean"]

    iou_grid = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
    score_grid = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
    valid_configs = []

    for min_iou in iou_grid:
        for min_score in score_grid:
            keep, rep = label_trust.filter_label_trust(
                gen_data, min_iou=min_iou, min_score=min_score, max_ghosts=0
            )
            audit_q = label_trust.audit_filter_quality(
                keep, audit_mask, audit_clean
            )
            if audit_q["clean_precision_kept"] >= 0.98:
                valid_configs.append({
                    "min_iou": min_iou,
                    "min_score": min_score,
                    "kept": rep["kept"],
                    "clean_precision_kept": audit_q["clean_precision_kept"],
                    "dirty_rejection_recall": audit_q["dirty_rejection_recall"],
                })

    if not valid_configs:
        print("Khong tim thay cau hinh dat clean_precision_kept >= 0.98")
        return

    best_cfg = max(
        valid_configs,
        key=lambda cfg: (cfg["kept"], -cfg["min_iou"], -cfg["min_score"]),
    )
    default_res = _eval_cp5_with_thresholds(pack, min_iou=0.60, min_score=0.55)
    tuned_res = _eval_cp5_with_thresholds(
        pack,
        min_iou=best_cfg["min_iou"],
        min_score=best_cfg["min_score"],
    )

    print("=== ST1: Tune Label Trust Thresholds ===")
    print(f"So cau hinh dat prec >= 0.98: {len(valid_configs)}")
    print(_format_row("Default", default_res))
    print(_format_row("Tuned  ", tuned_res))
    delta_nr = tuned_res["night_rain_recall"] - default_res["night_rain_recall"]
    print(f"Delta night_rain_recall: {delta_nr:+.4f}")


if __name__ == "__main__":
    main()
