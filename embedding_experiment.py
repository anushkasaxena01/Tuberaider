"""Compare sentence embeddings with existing handcrafted video features.
Uses mean-pooled Sentence-BERT comment embeddings per video.
Dataset and labels in this project are synthetic demonstration data.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'

# Existing interpretable video-level signals; text keyword rates are deliberately excluded
# from the embedding-only experiment.
BASE_FEATURES = ['comment_count', 'unique_users', 'daily_mean', 'daily_std', 'daily_peak', 'peak_ratio', 'duplicate_text_ratio', 'user_concentration', 'peak_detected']

def build_base_features(comments):
    c = comments.copy()
    c['timestamp'] = pd.to_datetime(c['timestamp'], errors='coerce', utc=True)
    c = c.dropna(subset=['timestamp', 'video_id']).copy()
    c['date'] = c['timestamp'].dt.floor('D')
    c['text'] = c['text'].fillna('').astype(str)
    c['user_id'] = c['user_id'].fillna('unknown').astype(str)
    c['normalized_text'] = c['text'].str.lower().str.strip()
    c['duplicate'] = c.duplicated(['video_id', 'normalized_text'], keep=False).astype(int)
    rows=[]
    for vid,g in c.groupby('video_id'):
        daily=g.groupby('date').size(); mean=float(daily.mean()); std=float(daily.std(ddof=0)); peak=float(daily.max())
        n=len(g); users=int(g.user_id.nunique())
        rows.append({'video_id':vid,'comment_count':n,'unique_users':users,'daily_mean':mean,'daily_std':std,'daily_peak':peak,'peak_ratio':peak/max(mean,1.0),'duplicate_text_ratio':float(g.duplicate.mean()),'user_concentration':1-users/max(n,1),'peak_detected':int(peak>mean+std and peak>=8)})
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data', default=str(DATA))
    ap.add_argument('--model', default=MODEL_NAME)
    ap.add_argument('--batch-size', type=int, default=64)
    args=ap.parse_args()
    data_dir=Path(args.data)
    comments=pd.read_csv(data_dir/'youtube_comments.csv')
    labels=pd.read_csv(data_dir/'video_labels.csv')
    comments['text']=comments['text'].fillna('').astype(str)
    # Embedding per comment, then average all comment vectors belonging to each video.
    print(f'Loading embedding model: {args.model}')
    encoder=SentenceTransformer(args.model)
    vectors=encoder.encode(comments['text'].tolist(), batch_size=args.batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    emb_cols=[f'emb_{i:03d}' for i in range(vectors.shape[1])]
    comment_emb=pd.DataFrame(vectors, columns=emb_cols)
    comment_emb.insert(0,'video_id',comments['video_id'].values)
    video_emb=comment_emb.groupby('video_id')[emb_cols].mean().reset_index()
    video_emb.to_csv(OUT/'video_level_sentence_embeddings.csv', index=False)

    base=build_base_features(comments)
    dataset=base.merge(video_emb,on='video_id').merge(labels[['video_id','gold_is_attack']],on='video_id')
    dataset.to_csv(OUT/'embedding_experiment_features.csv',index=False)
    y=dataset['gold_is_attack'].astype(int)
    if y.nunique()!=2: raise ValueError('Both label classes are required.')
    train_idx,test_idx=train_test_split(np.arange(len(dataset)),test_size=.25,random_state=42,stratify=y)
    feature_sets={
        'Sentence embeddings only': emb_cols,
        'Temporal/coordination baseline': BASE_FEATURES,
        'Embeddings + temporal/coordination': BASE_FEATURES+emb_cols
    }
    models={
        'Logistic Regression': lambda: make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced',random_state=42)),
        'SVM': lambda: make_pipeline(StandardScaler(),SVC(kernel='linear',class_weight='balanced')),
        'Random Forest': lambda: RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42)
    }
    rows=[]; reports={}
    for feature_name, cols in feature_sets.items():
        X=dataset[cols].replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy()
        for model_name, factory in models.items():
            model=factory(); model.fit(X[train_idx],y.iloc[train_idx]); pred=model.predict(X[test_idx])
            rows.append({'feature_set':feature_name,'model':model_name,'accuracy':accuracy_score(y.iloc[test_idx],pred),'precision':precision_score(y.iloc[test_idx],pred,zero_division=0),'recall':recall_score(y.iloc[test_idx],pred,zero_division=0),'macro_f1':f1_score(y.iloc[test_idx],pred,average='macro',zero_division=0),'weighted_f1':f1_score(y.iloc[test_idx],pred,average='weighted',zero_division=0)})
            reports[f'{feature_name} | {model_name}']=classification_report(y.iloc[test_idx],pred,target_names=['Non-Attack','Attack'],output_dict=True,zero_division=0)
            if feature_name=='Sentence embeddings only':
                safe=model_name.lower().replace(' ','_')
                disp=ConfusionMatrixDisplay(confusion_matrix(y.iloc[test_idx],pred,labels=[0,1]),display_labels=['Non-Attack','Attack'])
                fig,ax=plt.subplots(figsize=(5,4)); disp.plot(ax=ax,values_format='d',cmap='Blues'); ax.set_title(f'Embeddings Only - {model_name}'); fig.tight_layout(); fig.savefig(OUT/f'embedding_{safe}_confusion_matrix.png',dpi=160); plt.close(fig)
    result=pd.DataFrame(rows).sort_values('macro_f1',ascending=False)
    result.to_csv(OUT/'embedding_model_comparison.csv',index=False)
    (OUT/'embedding_classification_reports.json').write_text(json.dumps({'note':'Synthetic demo only; do not interpret as real-world performance.','test_rows':len(test_idx),'reports':reports},indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(11,5));
    for feature_name, group in result.groupby('feature_set'):
        ax.plot(group['model'],group['macro_f1'],marker='o',label=feature_name)
    ax.set_ylim(0,1.05); ax.set_ylabel('Macro F1-score'); ax.set_title('Text Embeddings vs Baseline Feature Sets'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT/'embedding_feature_set_comparison.png',dpi=160); plt.close(fig)
    print('\nComparison results:'); print(result.to_string(index=False)); print('\nOutputs saved in',OUT)

if __name__=='__main__': main()
