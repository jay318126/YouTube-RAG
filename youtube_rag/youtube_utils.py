"""Utilities for accepting YouTube URLs or video IDs."""

import re
from urllib.parse import urlparse, parse_qs


VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_video_id(user_input: str) -> str:

    value = user_input.strip()

    if not value:
        raise ValueError(
            "Please enter a YouTube URL or video ID."
        )

    # If user directly enters video ID
    if VIDEO_ID_PATTERN.fullmatch(value):
        return value

    parsed = urlparse(
        value if "://" in value else f"https://{value}"
    )

    host = parsed.netloc.lower().removeprefix("www.")

    video_id = None

    if host in {
        "youtu.be",
        "m.youtube.com",
        "youtube.com"
    }:

        if host == "youtu.be":

            video_id = parsed.path.strip("/").split("/")[0]

        else:

            query_id = parse_qs(parsed.query).get("v")

            if query_id:
                video_id = query_id[0]

            else:

                parts = [
                    part for part in parsed.path.split("/")
                    if part
                ]

                if (
                    len(parts) >= 2
                    and parts[0] in {"shorts", "embed", "live"}
                ):
                    video_id = parts[1]

    if (
        not video_id
        or not VIDEO_ID_PATTERN.fullmatch(video_id)
    ):

        raise ValueError(
            "Invalid YouTube URL or video ID. "
            "Please enter a supported YouTube link."
        )

    return video_id