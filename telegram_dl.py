"""
Telegram Channel Video Downloader
Downloads new videos from a public Telegram channel.
First run: prompts for phone + code (one-time). After that, session file handles auth.
"""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.tl.types import DocumentAttributeFilename

load_dotenv()

API_ID = int(os.getenv("TELEGRAM_API_ID", "0"))
API_HASH = os.getenv("TELEGRAM_API_HASH", "")
CHANNEL = os.getenv("TELEGRAM_CHANNEL", "")  # e.g. '@channelname' or -1001234567890
DOWNLOAD_DIR = Path("./video/telegram")
LIMIT = 50  # how many recent messages to scan

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)


def get_filename(message) -> str:
    """Build a unique filename from message date + original name."""
    date_prefix = message.date.strftime("%Y%m%d_%H%M%S")
    original = "video.mp4"
    if message.document:
        for attr in message.document.attributes:
            if isinstance(attr, DocumentAttributeFilename):
                original = attr.file_name
                break
    return f"{date_prefix}_{original}"


def progress_cb(current, total):
    pct = current * 100 / total
    print(f"\r  ↓ {pct:.1f}%  ({current // 1024 // 1024}MB / {total // 1024 // 1024}MB)", end="", flush=True)


async def main():
    if not API_ID or not API_HASH or not CHANNEL:
        print("ERROR: Set TELEGRAM_API_ID, TELEGRAM_API_HASH, TELEGRAM_CHANNEL in .env")
        sys.exit(1)

    # 'tg_session' file stores auth so you only log in once
    client = TelegramClient("tg_session", API_ID, API_HASH)
    await client.start()

    print(f"Scanning last {LIMIT} messages in {CHANNEL}...")
    downloaded = 0

    async for message in client.iter_messages(CHANNEL, limit=LIMIT):
        if not message.video and not (
            message.document
            and message.document.mime_type
            and message.document.mime_type.startswith("video/")
        ):
            continue

        filename = get_filename(message)
        filepath = DOWNLOAD_DIR / filename

        if filepath.exists():
            continue

        size_mb = (message.document.size / 1024 / 1024) if message.document else 0
        print(f"\n⬇ {filename} ({size_mb:.1f} MB)")
        await message.download_media(file=str(filepath), progress_callback=progress_cb)
        print()  # newline after progress
        downloaded += 1

    await client.disconnect()
    print(f"\nDone. Downloaded {downloaded} new video(s) to {DOWNLOAD_DIR}/")


if __name__ == "__main__":
    asyncio.run(main())
