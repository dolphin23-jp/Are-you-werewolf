"""Every offline phrase must be traceable to the cited public chat message."""

import json
import re
from pathlib import Path

from app.pages.phrasebook import ARCHIVES, LINES


def test_phrases_match_public_transcripts() -> None:
    artifacts = Path(__file__).resolve().parents[2] / "artifacts"
    public: dict[tuple[int, str], str] = {}
    for index, archive in enumerate(ARCHIVES):
        state = json.loads((artifacts / archive).read_text(encoding="utf-8"))["final_state"]
        # Match Player12 before Player1 when the roster uses numbered names.
        names = sorted((p["name"] for p in state["players"]), key=len, reverse=True)
        name_pattern = re.compile("|".join(map(re.escape, names)))
        for message in state["chat_log"]:
            if message["channel"] == "public":
                public[index, message["message_id"]] = name_pattern.sub("＠", message["content"])

    cited = set()
    for category, phrases in LINES.items():
        assert phrases, category
        for index, message_id, phrase in phrases:
            cited.add(index)
            source = public[index, message_id]
            assert phrase.strip() and phrase in source, (category, ARCHIVES[index], message_id)
    assert cited == set(range(len(ARCHIVES)))
