#!/usr/bin/env python3
"""
telegram_dl.py — Download meme videos from a public Telegram channel.

Usage:
    python telegram_dl.py              # Download up to LIMIT new videos
    python telegram_dl.py --limit 100  # Custom download limit
    python telegram_dl.py --dest ./video/custom  # Custom output directory

Requirements in .env:
    TELEGRAM_API_ID=...
    TELEGRAM_API_HASH=...
    TELEGRAM_CHANNEL=@channelname  (or numeric channel id)
"""

import argparse
import asyncio
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _require_env(key: str) -> str:
    val = os.environ.get(key, "").strip()
    if not val:
        print(f"✗ {key} not set in .env", file=sys.stderr)
        sys.exit(1)
    return val


async def _download_videos(channel: str, dest_dir: Path, limit: int) -> None:
    # Import here so missing telethon doesn't block --help
    try:
        from telethon import TelegramClient
        from telethon.tl.types import MessageMediaDocument
    except ImportError:
        print("✗ telethon not installed. Run: pip install telethon", file=sys.stderr)
        sys.exit(1)

    api_id = int(_require_env("TELEGRAM_API_ID"))
    api_hash = _require_env("TELEGRAM_API_HASH")

    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in dest_dir.glob("*.mp4")}

    print(f"📡 Connecting to Telegram...")
    print(f"   Channel: {channel}")
    print(f"   Limit:   {limit} messages")
    print(f"   Dest:    {dest_dir}/")
    print(f"   Already have {len(existing)} videos.")

    client = TelegramClient("telegram_session", api_id, api_hash)
    await client.start()  # type: ignore[arg-type]

    downloaded = 0
    skipped = 0
    errors = 0

    print(f"\nScanning messages...")
    async for msg in client.iter_messages(channel, limit=limit):
        if msg.media is None:
            continue
        if not isinstance(msg.media, MessageMediaDocument):
            continue
        if not hasattr(msg.media, "document"):
            continue

        doc = msg.media.document

        # Filter: only video/mp4 documents
        mime = getattr(doc, "mime_type", "") or ""
        if "video" not in mime:
            continue

        # Build filename: YYYYMMDD_<original_name>.mp4
        date_str = msg.date.strftime("%Y%m%d") if msg.date else "unknown"
        attrs = getattr(doc, "attributes", [])
        orig_name = "video"
        for attr in attrs:
            if hasattr(attr, "file_name") and attr.file_name:
                orig_name = Path(attr.file_name).stem
                break

        fname = f"{date_str}_{orig_name}.mp4"

        # Skip if already downloaded
        if fname in existing:
            skipped += 1
            continue

        def _progress(current: int, total: int) -> None:
            if total and total > 0:
                pct = current / total * 100
                print(f"\r  ↓ {fname[:40]}: {pct:.1f}%", end="", flush=True)

        try:
            await client.download_media(msg, file=str(dest_dir / fname),
                                        progress_callback=_progress)
            print(f"\r  ✓ {fname}")
            existing.add(fname)
            downloaded += 1
        except Exception as e:
            print(f"\r  ✗ {fname}: {e}")
            errors += 1

    await client.disconnect()

    print(f"\n{'='*50}")
    print(f"📥 Downloaded: {downloaded}")
    print(f"   Skipped (already exist): {skipped}")
    if errors:
        print(f"   Errors: {errors}")
    print(f"📁 Output: {dest_dir}/")

    if downloaded > 0:
        print(f"\n💡 Tip: Run 'python setup_rag.py annotate' to annotate new videos.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download meme videos from a Telegram channel"
    )
    parser.add_argument("--limit", type=int, default=50,
                        help="Max messages to scan (default: 50)")
    parser.add_argument("--dest", type=Path, default=None,
                        help="Download directory (default: ./video/telegram/)")
    args = parser.parse_args()

    channel = _require_env("TELEGRAM_CHANNEL")
    dest = args.dest or Path("./video/telegram")

    asyncio.run(_download_videos(channel=channel, dest_dir=dest, limit=args.limit))


if __name__ == "__main__":
    main()
