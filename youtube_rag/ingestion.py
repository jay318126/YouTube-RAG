"""Fetch a YouTube transcript."""

from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled
)

from youtube_rag.config import LANGUAGES


def fetch_transcript(video_id: str) -> str:

    try:

        transcript_items = (
            YouTubeTranscriptApi()
            .fetch(video_id, languages=LANGUAGES)
            .to_raw_data()
        )

    except TranscriptsDisabled as exc:

        raise RuntimeError(
            "Captions are disabled for this YouTube video."
        ) from exc

    except Exception as exc:

        raise RuntimeError(
            "Could not fetch transcript. "
            "Check whether the video is public and has captions."
        ) from exc

    transcript = " ".join(
        item.get("text", "")
        for item in transcript_items
    ).strip()

    if not transcript:

        raise RuntimeError(
            "The transcript is empty."
        )

    return transcript