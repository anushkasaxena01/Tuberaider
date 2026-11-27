"""Generate a deterministic synthetic dataset for the educational prototype."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
rng = np.random.default_rng(2026)

normal_texts = [
    "I enjoyed this video and the explanation.",
    "Interesting discussion, thanks for sharing.",
    "I disagree with this point but respect the discussion.",
    "Can someone explain the main idea?",
    "This is a useful news report.",
    "I am sharing this for research example."
]
attack_texts = [
    "Everyone go comment at 8pm.",
    "Raid now and flood comments with the same message.",
    "Copy paste this and share this with everyone.",
    "This is a threat and targeted harassment.",
    "They should be intimidated and attacked.",
    "Mass report this and go comment now."
]
communities = ["community_A", "community_B", "community_C", "unrelated"]

videos, comments, source_posts = [], [], []
comment_counter = 1
base = pd.Timestamp("2026-01-01T00:00:00Z")

for i in range(120):
    video_id = f"video_{i+1:03d}"
    is_attack = int(i % 2 == 0)
    community = communities[(i // 2) % len(communities)] if is_attack else "unrelated"
    videos.append({
        "video_id": video_id,
        "gold_is_attack": is_attack,
        "gold_source_community": community,
        "annotation_confidence": "synthetic_demo",
        "annotator_note": "Generated label for software demonstration only"
    })
    source_posts.append({
        "post_id": f"post_{i+1:03d}",
        "video_id": video_id,
        "source_community": community,
        "post_timestamp": (base + pd.Timedelta(days=i)).isoformat(),
        "post_text": "Synthetic source post referring to " + video_id
    })

    total = int(rng.integers(35, 65))
    for j in range(total):
        if is_attack:
            # Concentrate many comments into a short burst and repeat some text.
            day_offset = int(rng.choice([0, 0, 0, 1, 2, 3, 4, 5]))
            text = rng.choice(attack_texts if rng.random() < 0.72 else normal_texts)
            user_num = int(rng.integers(1, 28))
        else:
            day_offset = int(rng.integers(0, 6))
            text = rng.choice(normal_texts if rng.random() < 0.94 else attack_texts[:2])
            user_num = int(rng.integers(1, 55))

        timestamp = base + pd.Timedelta(days=i) + pd.Timedelta(days=day_offset,
                                                               minutes=int(rng.integers(0, 1440)))
        comments.append({
            "video_id": video_id,
            "comment_id": f"comment_{comment_counter:06d}",
            "user_id": f"user_{user_num:03d}",
            "timestamp": timestamp.isoformat(),
            "text": str(text),
            "source_community": community
        })
        comment_counter += 1

pd.DataFrame(comments).to_csv(DATA / "youtube_comments.csv", index=False)
pd.DataFrame(videos).to_csv(DATA / "video_labels.csv", index=False)
pd.DataFrame(source_posts).to_csv(DATA / "source_posts.csv", index=False)

dictionary = [
    ("video_id", "Identifier for target video"),
    ("comment_id", "Unique synthetic comment identifier"),
    ("user_id", "Synthetic pseudonymous user identifier"),
    ("timestamp", "UTC timestamp of comment"),
    ("text", "Synthetic comment text"),
    ("source_community", "Synthetic source-community label"),
    ("gold_is_attack", "Synthetic binary target label; not human-annotated"),
    ("gold_source_community", "Synthetic source-community target"),
    ("rule_is_attack", "Heuristic candidate flag; requires human review"),
    ("hate_keyword_rate", "Share of comments with at least one lexicon hit"),
    ("coordination_phrase_rate", "Share of comments containing coordination phrases"),
    ("duplicate_text_ratio", "Share of comments whose normalized text is duplicated"),
    ("peak_detected", "Simple daily-volume anomaly indicator")
]
pd.DataFrame(dictionary, columns=["column", "description"]).to_csv(
    DATA / "data_dictionary.csv", index=False
)
print(f"Created {len(videos)} videos and {len(comments)} synthetic comments in {DATA}")
