"""
migrate_layer_order.py — разовая миграция БД после исправления порядка слоёв.

До исправления tmm_reflection считал стек в обратном порядке, поэтому в старых
записях состав записан «вверх ногами» по отношению к посчитанному RC.

Скрипт для каждого покрытия:
  1. определяет, в каком порядке считались сохранённые значения (по кривой
     RC(f), а если её нет — по max RC);
  2. у старых записей разворачивает слои, толщины и чувствительность,
     обновляет config_hash. Записи, уже сделанные исправленным кодом, не трогает;
  3. пересчитывает max RC, полосу, is_valid, rank, score и кривую RC(f)
     (для прогонов Inverse Design — max RC и полоса только по целевой полосе).

Ничего не удаляет. Перед изменением создаёт копию БД. Повторный запуск безопасен.

Запуск:
    python migrate_layer_order.py --dry-run          # только отчёт
    python migrate_layer_order.py                    # БД по умолчанию
    python migrate_layer_order.py --db путь/к/rc_absorber.db
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
from datetime import datetime

import numpy as np

from database import Database, DEFAULT_DB_PATH, _hash_coating
from db_viewer import build_plot_context
from physics import (tmm_reflection, compute_bandwidth, rank_configurations,
                     clear_caches)

log = logging.getLogger("rc_opt")

TOL_DB = 1e-3


def _backup(db: Database) -> str:
    """Копия через SQLite API: учитывает данные, ещё лежащие в WAL-файле."""
    path = f"{db.db_path}.{datetime.now():%Y%m%d_%H%M%S}.bak"
    dst = sqlite3.connect(path)
    db._conn.backup(dst)
    dst.close()
    return path


def _target_band(db: Database, run_id: int):
    """(f_lo, f_hi) для прогона Inverse Design, иначе None."""
    for t in db.list_design_targets():
        if t["comment"] == f"run_id={run_id}":
            return t["f_lo_hz"], t["f_hi_hz"]
    return None


def _band_mask(freqs, band):
    if band is None:
        return np.ones(len(freqs), dtype=bool)
    return (freqs >= band[0]) & (freqs <= band[1])


def _analyse(db: Database, full: dict, band) -> dict:
    cfg, freqs, mats, _ = build_plot_context(db, full)
    mask = _band_mask(freqs, band)
    seq, hs = cfg["sequence"], cfg["hs"]

    rc_as_is   = tmm_reflection(freqs, seq, hs, mats)              # как записано
    rc_flipped = tmm_reflection(freqs, seq[::-1], hs[::-1], mats)  # как считал старый код

    curve = full.get("rc_curve_db")
    if curve is not None and len(curve) == len(freqs):
        err_as_is   = float(np.max(np.abs(rc_as_is - curve)))
        err_flipped = float(np.max(np.abs(rc_flipped - curve)))
    else:
        err_as_is   = abs(float(np.max(rc_as_is[mask])) - full["max_rc_db"])
        err_flipped = abs(float(np.max(rc_flipped[mask])) - full["max_rc_db"])

    palindrome = seq == seq[::-1] and np.allclose(hs, hs[::-1])
    # Оставляем порядок, только если значения явно получены исправленным кодом
    keep = palindrome or (err_as_is < TOL_DB and err_flipped >= TOL_DB)
    uncertain = not palindrome and (err_as_is < TOL_DB) == (err_flipped < TOL_DB)

    rc = rc_as_is if keep else rc_flipped
    return {
        "coating_id": full["coating_id"], "flip": not keep,
        "uncertain": uncertain, "full": full, "rc": rc, "freqs": freqs,
        "max_rc": float(np.max(rc[mask])), "eval_rc": rc[mask],
        "eval_freqs": freqs[mask], "total_mm": full["total_thickness_mm"],
    }


def migrate(db_path: str = DEFAULT_DB_PATH, dry_run: bool = False) -> dict:
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"БД не найдена: {db_path}")

    db = Database(db_path)
    plan = []   # (run, [записи])
    summary = {"total": 0, "flipped": 0, "kept": 0, "uncertain": 0,
               "skipped": 0, "dry_run": dry_run}

    for run in db.list_runs():
        band = _target_band(db, run["run_id"])
        items = []
        for c in db.list_coatings(run_id=run["run_id"]):
            summary["total"] += 1
            try:
                item = _analyse(db, db.get_coating(c["coating_id"]), band)
            except ValueError as e:
                log.warning(f"  Покрытие #{c['coating_id']}: пропущено ({e})")
                summary["skipped"] += 1
                continue
            items.append(item)
            summary["flipped" if item["flip"] else "kept"] += 1
            if item["uncertain"]:
                summary["uncertain"] += 1
                log.warning(f"  Покрытие #{c['coating_id']}: порядок по сохранённым "
                            f"данным определить нельзя, считаю записью старого кода")
        threshold = run["rc_threshold_db"]
        for item in items:
            item["bandwidth_ghz"] = compute_bandwidth(
                item["eval_rc"], item["eval_freqs"], threshold)
        plan.append((threshold, rank_configurations(items, rc_threshold=threshold)))
        clear_caches()

    if not dry_run:
        log.info(f"Резервная копия БД: {_backup(db)}")
        conn = db._conn
        with conn:   # одна транзакция: либо всё, либо ничего
            # Временные хэши, чтобы A→B и B→A не столкнулись при развороте
            for _, items in plan:
                for it in items:
                    if it["flip"]:
                        conn.execute("UPDATE coatings SET config_hash=? WHERE coating_id=?",
                                     (f"tmp_{it['coating_id']}", it["coating_id"]))
            for threshold, items in plan:
                for it in items:
                    full, cid = it["full"], it["coating_id"]
                    if it["flip"]:
                        seq = full["sequence_material_ids"][::-1]
                        hs = full["thicknesses_mm"][::-1]
                        sens = full["sensitivity"]
                        if sens.get("per_layer_dRC"):
                            sens["per_layer_dRC"] = sens["per_layer_dRC"][::-1]
                        h = _hash_coating(seq, hs)
                        try:
                            conn.execute("UPDATE coatings SET config_hash=? "
                                         "WHERE coating_id=?", (h, cid))
                        except sqlite3.IntegrityError:
                            conn.execute("UPDATE coatings SET config_hash=? "
                                         "WHERE coating_id=?", (f"{h}_dup{cid}", cid))
                        conn.execute(
                            "UPDATE coatings SET sequence_material_ids=?, thicknesses_mm=?, "
                            "sensitivity_json=? WHERE coating_id=?",
                            (json.dumps(seq), json.dumps(hs),
                             json.dumps(sens, ensure_ascii=False) if sens else None, cid))
                    if full.get("rc_curve_db") is not None:
                        conn.execute(
                            "UPDATE coatings SET rc_curve_freq_hz=?, rc_curve_db=? "
                            "WHERE coating_id=?",
                            (json.dumps(it["freqs"].tolist()),
                             json.dumps(it["rc"].tolist()), cid))
                    conn.execute(
                        "UPDATE coatings SET max_rc_db=?, bandwidth_ghz=?, is_valid=?, "
                        "rank=?, score=? WHERE coating_id=?",
                        (it["max_rc"], it["bandwidth_ghz"],
                         int(it["max_rc"] <= threshold), it.get("rank"),
                         it.get("score"), cid))

    db.close()
    log.info(f"Готово: всего {summary['total']}, развёрнуто {summary['flipped']}, "
             f"оставлено {summary['kept']}, неоднозначных {summary['uncertain']}, "
             f"пропущено {summary['skipped']}"
             + (" (dry-run, БД не изменена)" if dry_run else ""))
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-8s  %(message)s")
    p = argparse.ArgumentParser(description="Миграция БД: порядок слоёв и метрики")
    p.add_argument("--db", default=DEFAULT_DB_PATH)
    p.add_argument("--dry-run", action="store_true", help="Не менять БД")
    args = p.parse_args()
    migrate(args.db, args.dry_run)


if __name__ == "__main__":
    main()
