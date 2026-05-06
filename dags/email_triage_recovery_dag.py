"""
Recovery DAG: trigger ONE compensatory run for `email_triage` after downtime.

Behavior:
- Runs every 30 minutes.
- If current IST time is before 8:00 PM, does nothing.
- If current IST time is after 8:00 PM and `email_triage` has no run for today's
  8 PM window, triggers exactly one manual run.
- If the machine was offline for many days, it still triggers only one run when
  scheduler resumes (not one per missed day).
"""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.api.common.trigger_dag import trigger_dag
from airflow.models import DagRun
from airflow.operators.python import PythonOperator
from airflow.utils.session import create_session

TARGET_DAG_ID = "email_triage"
TZ = "Asia/Kolkata"


def trigger_once_if_missed() -> None:
    now_ist = pendulum.now(TZ)
    cutoff_ist = now_ist.replace(hour=20, minute=0, second=0, microsecond=0)
    print(
        f"[recovery] Scheduler tick received. now_ist={now_ist.to_datetime_string()} "
        f"cutoff_ist={cutoff_ist.to_datetime_string()}"
    )

    if now_ist < cutoff_ist:
        print(f"[recovery] Before 8 PM IST ({now_ist}); nothing to do.")
        return

    cutoff_utc = cutoff_ist.in_timezone("UTC")
    with create_session() as session:
        already_ran = (
            session.query(DagRun)
            .filter(DagRun.dag_id == TARGET_DAG_ID, DagRun.logical_date >= cutoff_utc)
            .first()
            is not None
        )
    print(
        f"[recovery] Checked {TARGET_DAG_ID} runs since "
        f"{cutoff_utc.to_datetime_string()} UTC; already_ran={already_ran}"
    )

    if already_ran:
        print("[recovery] A run already exists for today's window; skipping.")
        return

    run_id = f"recovery__{now_ist.format('YYYYMMDDTHHmmss')}"
    trigger_dag(dag_id=TARGET_DAG_ID, run_id=run_id, conf={"triggered_by": "recovery_dag"})
    print(f"[recovery] Triggered one compensatory run: {run_id}")


default_args = {
    "owner": "jitesh",
    "retries": 0,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="email_triage_recovery",
    description="Trigger one compensatory email_triage run after missed schedules.",
    schedule="*/30 * * * *",  # poll every 30 minutes
    start_date=pendulum.datetime(2026, 3, 20, tz=TZ),
    catchup=False,
    default_args=default_args,
    max_active_runs=1,
    tags=["email", "recovery"],
) as dag:
    check_and_trigger = PythonOperator(
        task_id="check_and_trigger_once",
        python_callable=trigger_once_if_missed,
    )

