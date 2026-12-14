"""Facade re-exporting sensor, results, and live SQLite stores."""

import os
from typing import Optional

from paths import _data_path
from data import sensor_store, results_store, live_store

from data.sensor_store import (
    SENSOR_DB_PATH,
    connect_db,
    ensure_sensor_db,
    bulk_write_sensor_rows,
    get_dates_available,
    get_readings_for_date,
    iter_sensor_patient_chunks,
)
from data.results_store import (
    RESULTS_DB_PATH,
    flush_results_writer,
    reset_results_state,
    get_rolling_window,
    get_all_result_patient_ids,
    get_all_patient_ids_in_db2,
    get_patient_history,
    get_all_patients_latest,
    get_day_overview,
    get_critical_timeline,
    get_predictions_for_patient,
    get_all_latest_predictions,
    get_bulk_rolling_windows,
    store_alert,
    get_alerts_from_db,
    get_history_counts,
)
from data.live_store import (
    LIVE_DB_PATH,
    reset_live_connections,
    normalize_summary_row,
    init_live_db,
    store_tick_results,
    get_patient_window,
    store_live_predictions,
    store_live_prediction,
    get_latest_predictions,
    get_latest_patient_states,
    get_latest_tick_stats,
    get_tick_series,
    get_latest_session,
    get_session_summary,
    search_live_patient,
    store_live_alerts,
    store_live_alert,
    get_live_alerts,
)


def refresh_paths(data_dir: Optional[str] = None):
    """Rebind DB paths after changing HEARTH_DATA_DIR (primarily for tests)."""
    global SENSOR_DB_PATH, RESULTS_DB_PATH, LIVE_DB_PATH
    if data_dir is not None:
        os.environ["HEARTH_DATA_DIR"] = data_dir
    sensor_path = os.environ.get("HEARTH_SENSOR_DB") or _data_path("hearth_sensor.db")
    results_path = _data_path("hearth_results.db")
    live_path = _data_path("hearth_live.db")

    sensor_store.SENSOR_DB_PATH = sensor_path
    SENSOR_DB_PATH = sensor_path
    results_store.reset_results_state(results_path)
    RESULTS_DB_PATH = results_path
    live_store.reset_live_connections(live_path)
    LIVE_DB_PATH = live_path
