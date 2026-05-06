"""
Daily job: triage Primary inbox emails with Ollama and apply Gmail labels.

Default selection: Primary tab messages that do NOT yet have any of your triage
category labels (read or unread). Opening an email no longer hides it from a run.

Pass --unread-only to restore the old behavior (only unread Primary messages).

Pass --all-tabs to widen scope (see --help).

By default only mail **newer than 90 days** is considered (Gmail `newer_than:90d`), so
untagged mode does not walk your entire Primary history. Use `--since-days 0` for no
date limit, or `--since-days 30` to tune. Use `--max` to cap how many IDs are fetched.

Usage:
    python run.py                    # untagged Primary, last 90 days, no max cap
    python run.py --since-days 0     # untagged Primary, all time (can be huge)
    python run.py --unread-only      # legacy: unread Primary only
    python run.py --all-tabs         # untagged across all inbox tabs
    python run.py --all-tabs --unread-only   # unread in all tabs (legacy)
    python run.py --max 200          # cap at 200 emails
    python run.py --dry-run          # classify only, skip applying labels to Gmail
    python run.py --cache            # skip re-downloading if today's CSV already exists
    python run.py --mark-read        # after applying labels, remove UNREAD (mark as read)
    python run.py --model llama3:8b  # use a different Ollama model

By default emails are always re-fetched from Gmail. Pass --cache to reuse today's
existing CSV (useful when tweaking the prompt without waiting for a fresh download).
"""

from __future__ import annotations

import argparse
import os
import logging
from datetime import datetime
from typing import get_args

import pandas as pd
from tqdm.auto import tqdm

import urllib.request

from utils.gmail import (
    get_service,
    get_label_map,
    list_message_ids,
    parse_message,
    safe_get_message,
)
from utils.classifier import get_ollama_client, classify_email, DEFAULT_MODEL
from utils.prompts import Category

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

DATA_DIR = "data"
_DATE = datetime.now().strftime("%d%b%Y")   # e.g. 19Mar2026

_EMPTY_EMAIL_COLUMNS = ["id", "date", "from", "subject", "body_text", "labels"]


def _csv_path(all_tabs: bool, unread_only: bool, since_days: int) -> str:
    """Single output file per selection mode + date window + date (overwrites in-place)."""
    if all_tabs:
        key = "all_unread" if unread_only else "all_untagged"
    else:
        key = "primary_unread" if unread_only else "primary_untagged"
    age = f"{since_days}d" if since_days > 0 else "full"
    return f"{DATA_DIR}/gmail_triage_{key}_{age}_{_DATE}.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify Gmail inbox emails with Ollama (default: untagged Primary).",
    )
    parser.add_argument(
        "--max", type=int, default=None, metavar="N",
        help="Cap how many message IDs Gmail returns for this run (default: no limit)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Classify only — skip applying labels to Gmail",
    )
    parser.add_argument(
        "--mark-read", action="store_true",
        help="After applying each label, mark the message as read (remove UNREAD). "
             "Default: leave read/unread unchanged.",
    )
    parser.add_argument(
        "--unread-only", action="store_true",
        help="Only messages with UNREAD (legacy). Default: any read state, but missing "
             "triage labels in Primary (or all tabs with --all-tabs).",
    )
    parser.add_argument(
        "--all-tabs", action="store_true",
        help="Widen search beyond Primary: untagged (default) or unread (--unread-only) "
             "across the whole inbox.",
    )
    parser.add_argument(
        "--since-days",
        type=int,
        default=90,
        metavar="N",
        help="Only messages newer than N days (Gmail newer_than:Nd). Default 90. "
             "Use 0 for no date limit (can match years of Primary mail in untagged mode).",
    )
    parser.add_argument(
        "--cache", action="store_true",
        help="Load from an existing CSV for today instead of re-fetching from Gmail. "
             "Useful when tweaking the prompt without re-downloading.",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, metavar="MODEL",
        help=f"Ollama model to use (default: {DEFAULT_MODEL})",
    )
    return parser.parse_args()


def _check_ollama(base_url: str = "http://localhost:11434") -> None:
    """Warn early if Ollama is unreachable — avoids silent None classifications."""
    try:
        urllib.request.urlopen(base_url, timeout=3)
    except Exception as e:
        logger.warning(
            "Ollama not reachable at %s (%s). "
            "All classifications will return None. "
            "If running inside WSL2, see README for mirrored-networking setup.",
            base_url, e,
        )


def build_list_query(
    *,
    all_tabs: bool,
    unread_only: bool,
    name_to_id: dict[str, str],
    since_days: int,
) -> str:
    """Gmail search string: inbox scope + triage label negations + optional newer_than."""
    categories = list(get_args(Category))
    present = [c for c in categories if c in name_to_id]
    neg = " ".join(f"-label:{c}" for c in present)

    if not unread_only and not present:
        logger.error(
            "No Category names from prompts.py matched Gmail label names — the search has "
            "NO -label: exclusions. You will match almost all Primary mail. "
            "Create Gmail labels whose names exactly match each Category literal."
        )
    elif not unread_only and len(present) < len(categories):
        missing = [c for c in categories if c not in name_to_id]
        logger.warning(
            "Partial triage label match: excluding %d/%d categories in search. "
            "Messages tagged only with missing names will still appear: %s",
            len(present),
            len(categories),
            missing,
        )

    if unread_only:
        if all_tabs:
            q = f"in:inbox is:unread {neg}".strip()
        else:
            q = f"in:inbox is:unread category:primary {neg}".strip()
    else:
        logger.info(
            "Untagged-mode search excludes %d triage label(s) via -label:… (%s …)",
            len(present),
            ", ".join(present[:3]) if present else "(none)",
        )
        if all_tabs:
            q = f"in:inbox {neg}".strip()
        else:
            q = f"in:inbox category:primary {neg}".strip()

    if since_days > 0:
        q = f"{q} newer_than:{since_days}d"
        logger.info("Date filter: newer_than:%dd (pass --since-days 0 to disable)", since_days)
    else:
        logger.warning(
            "No date filter (--since-days 0). Untagged mode can match years of Primary mail."
        )

    return q.strip()


def _check_labels(name_to_id: dict) -> None:
    categories = list(get_args(Category))
    present = [c for c in categories if c in name_to_id]
    missing = [c for c in categories if c not in name_to_id]
    logger.info("Gmail labels found (%d/%d): %s", len(present), len(categories), present)
    if missing:
        logger.warning(
            "Gmail labels MISSING (%d) — classified but NOT applied to inbox: %s",
            len(missing), missing,
        )


def fetch_emails(service, id_to_name: dict, max_emails: int | None, query: str) -> pd.DataFrame:
    ids = list_message_ids(service, q=query, max_fetch=max_emails)
    logger.info("Found %d messages to process", len(ids))
    if not ids:
        logger.info("No message IDs matched — nothing to download or classify.")
        return pd.DataFrame(columns=_EMPTY_EMAIL_COLUMNS)
    rows = []
    for mid in tqdm(ids, desc="Downloading emails"):
        rec = safe_get_message(service, mid)
        row = parse_message(rec, id_to_name)
        rows.append(row)
    return pd.DataFrame(rows)


def run_classification(df: pd.DataFrame, client, model: str) -> pd.DataFrame:
    if len(df) == 0:
        logger.info("Skipping classification — no rows.")
        df = df.copy()
        df["category"] = pd.Series(dtype="object")
        df["reason"] = pd.Series(dtype="object")
        return df

    tqdm.pandas(desc="Classifying emails")

    def classify_row(row):
        cat, reason = classify_email(client, row["subject"], row["body_text"], model=model)
        return pd.Series({"category": cat, "reason": reason})

    out = df.progress_apply(classify_row, axis=1)
    df["category"] = out["category"]
    df["reason"] = out["reason"]
    return df


def display_summary(df: pd.DataFrame) -> None:
    """Print category / reason value counts only (no full dataframe)."""
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  CLASSIFICATION SUMMARY  ({len(df)} emails)")
    print(sep)

    if len(df) == 0:
        print("\n(no rows)\n")
        print(sep + "\n")
        return

    if "category" not in df.columns:
        print("\n(no category column yet)\n")
        print(sep + "\n")
        return

    counts = df["category"].value_counts(dropna=False)
    total = int(len(df))
    print("\nCategory value counts:")
    for cat, n in counts.items():
        pct = (100.0 * n / total) if total else 0.0
        print(f"  {str(cat):<38} {int(n):>5}  ({pct:5.1f}%)")

    if "reason" in df.columns:
        null_reasons = int(df["reason"].isna().sum())
        if null_reasons:
            print(f"\nMissing reason: {null_reasons}")

    print(sep + "\n")


def apply_labels_to_gmail(
    service, df: pd.DataFrame, name_to_id: dict, *, mark_read: bool = False
) -> tuple[int, int, list]:
    applied, skipped, errors = 0, 0, []
    if len(df) == 0:
        logger.info("Skipping Gmail label updates — no rows.")
        return applied, skipped, errors

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Applying to Gmail"):
        msg_id = row.get("id")
        category = row.get("category")
        if pd.isna(category) or not category:
            skipped += 1
            continue
        label_id = name_to_id.get(category)
        if not label_id:
            skipped += 1
            continue
        try:
            body: dict = {"addLabelIds": [label_id]}
            if mark_read:
                body["removeLabelIds"] = ["UNREAD"]
            service.users().messages().modify(userId="me", id=msg_id, body=body).execute()
            applied += 1
        except Exception as e:
            errors.append({"id": msg_id, "category": category, "error": str(e)})
    return applied, skipped, errors


def main() -> None:
    args = parse_args()

    service = get_service()
    id_to_name = get_label_map(service)
    name_to_id = {name: lid for lid, name in id_to_name.items()}

    _check_labels(name_to_id)
    _check_ollama()

    query = build_list_query(
        all_tabs=args.all_tabs,
        unread_only=args.unread_only,
        name_to_id=name_to_id,
        since_days=args.since_days,
    )
    logger.info("Fetching: %s", query)

    csv_path = _csv_path(args.all_tabs, args.unread_only, args.since_days)
    os.makedirs(DATA_DIR, exist_ok=True)
    if args.cache and os.path.exists(csv_path):
        logger.info("Cache hit — loading emails from %s", csv_path)
        df = pd.read_csv(csv_path)
    else:
        if args.cache:
            logger.info("Cache miss (file not found) — fetching from Gmail")
        df = fetch_emails(service, id_to_name, args.max, query)
        df.to_csv(csv_path, index=False)
        logger.info("Saved %d raw emails to %s", len(df), csv_path)

    if len(df) == 0:
        logger.info("No emails in this run — skipping LLM and Gmail updates.")
        display_summary(df)
        if args.dry_run:
            logger.info("Dry run — skipped applying labels to Gmail.")
        return

    client = get_ollama_client()
    df = run_classification(df, client, args.model)

    display_summary(df)

    df.to_csv(csv_path, index=False)
    logger.info("Saved %d emails (with classifications) to %s", len(df), csv_path)

    if not args.dry_run:
        applied, skipped, errors = apply_labels_to_gmail(
            service, df, name_to_id, mark_read=args.mark_read
        )
        if args.mark_read:
            logger.info("Applied label + mark read: %d | Skipped: %d", applied, skipped)
        else:
            logger.info("Applied label: %d | Skipped: %d", applied, skipped)
        if errors:
            logger.warning("Errors: %d", len(errors))
            for e in errors[:5]:
                logger.warning("  %s", e)
    else:
        logger.info("Dry run — skipped applying labels to Gmail.")


if __name__ == "__main__":
    main()
