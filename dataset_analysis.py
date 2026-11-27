"""Exploratory analysis for the included TUBERAIDER-style demo dataset.
All records are synthetic; outputs are descriptive only.
"""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

comments = pd.read_csv(DATA / 'youtube_comments.csv')
labels = pd.read_csv(DATA / 'video_labels.csv')

# Basic integrity and text statistics
comments['text'] = comments['text'].fillna('').astype(str)
comments['timestamp_parsed'] = pd.to_datetime(comments['timestamp'], errors='coerce', utc=True)
comments['text_length_chars'] = comments['text'].str.len()
comments['text_length_words'] = comments['text'].str.split().str.len()

video_counts = comments.groupby('video_id').agg(
    comment_count=('comment_id', 'count'),
    unique_users=('user_id', 'nunique'),
    duplicate_text_rows=('text', lambda s: int(s.duplicated(keep=False).sum())),
    mean_text_length=('text_length_words', 'mean'),
    first_comment=('timestamp_parsed', 'min'),
    last_comment=('timestamp_parsed', 'max')
).reset_index()
video_summary = video_counts.merge(labels, on='video_id', how='left')
video_summary.to_csv(OUT / 'dataset_video_summary.csv', index=False)

class_counts = labels['gold_is_attack'].value_counts(dropna=False).sort_index()
source_counts = labels['gold_source_community'].value_counts(dropna=False)
missing = pd.DataFrame({
    'column': comments.columns,
    'missing_count': [int(comments[c].isna().sum()) for c in comments.columns]
})
missing.to_csv(OUT / 'dataset_missing_values.csv', index=False)

# Class distribution chart
fig, ax = plt.subplots(figsize=(5.5, 4))
class_counts.rename(index={0: 'Non-Attack', 1: 'Attack'}).plot(kind='bar', ax=ax)
ax.set_title('Synthetic Video Label Distribution')
ax.set_xlabel('Label')
ax.set_ylabel('Number of Videos')
fig.tight_layout()
fig.savefig(OUT / 'dataset_class_distribution.png', dpi=160)
plt.close(fig)

summary = {
    'dataset_type': 'synthetic educational demo; not real YouTube data',
    'comments_rows': int(len(comments)),
    'unique_videos_in_comments': int(comments['video_id'].nunique()),
    'unique_comment_ids': int(comments['comment_id'].nunique()),
    'unique_users': int(comments['user_id'].nunique()),
    'duplicate_comment_id_rows': int(comments['comment_id'].duplicated().sum()),
    'missing_timestamps': int(comments['timestamp_parsed'].isna().sum()),
    'missing_text_rows': int(comments['text'].eq('').sum()),
    'label_rows': int(len(labels)),
    'unmatched_comment_video_ids': int((~comments['video_id'].isin(labels['video_id'])).sum()),
    'class_distribution': {str(k): int(v) for k, v in class_counts.items()},
    'source_community_distribution': {str(k): int(v) for k, v in source_counts.items()},
    'mean_comment_words': float(comments['text_length_words'].mean()),
    'median_comment_words': float(comments['text_length_words'].median()),
    'note': 'Synthetic labels and generated comments cannot establish real-world model performance.'
}
(OUT / 'dataset_analysis.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
print('\nSaved dataset analysis files in:', OUT)
