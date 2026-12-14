"""V10 follow-up: is the decoder's side reading better than CURE's, or only more selective? Per set: CURE's side accuracy on the rows
where the decoder commits, both on the rows where both commit, and CURE's accuracy by reference box area quartile and by label.

    python scripts/v10_selection.py
"""
import sys, json, pandas as pd
sys.path.insert(0, 'scripts')
import v10_read as r
from v10_read import fa
k = fa.kernel(); test = k.test_rows(fa.CACHE)
tables = [r.test_table(pd.read_csv('output/kaggle/v06b/v2/analysis/per_phrase_long.csv'), test[test.dataset.eq("ChestX-Det10")])]
pq = pd.read_csv('output/kaggle/v08e/v1/read/per_query.csv')
p = pd.DataFrame([json.loads(x) for x in open('output/kaggle/v10b/v1/predictions.jsonl')])
fr = pd.read_csv('output/kaggle/v08e/v1/fresh_rows.csv').set_index("sample").image_id
pg = test[test.dataset.eq("PadChest-GR")].set_index("sample").patient_id
tables.append(r.add_decoder(r.cure_table(pq, "fresh", "true_side", "false_side", fr), p, "ChestX-Det10", "fresh"))
tables.append(r.add_decoder(r.cure_table(pq, "PadChest-GR", "original", "swapped", pg), p, "PadChest-GR", "test"))
for t in tables:
    st = t.set.iloc[0]
    one = lambda h: h.isin(["imgL", "imgR"])
    dc, cc = one(t.dec0), one(t.cure0)
    both = dc & cc
    print(f"{st}: n={len(t)} dec commits {dc.mean():.3f}; on those: dec correct {(t.dec0==t.gt_half)[dc].mean():.3f}, "
          f"CURE commits {cc[dc].mean():.3f}, CURE correct among its commits there {(t.cure0==t.gt_half)[both].mean():.3f}; "
          f"on rows dec abstains: CURE correct among commits {(t.cure0==t.gt_half)[cc & ~dc].mean():.3f} (n {int((cc&~dc).sum())}); "
          f"both commit n {int(both.sum())}: dec {(t.dec0==t.gt_half)[both].mean():.3f} CURE {(t.cure0==t.gt_half)[both].mean():.3f} agree {(t.dec0==t.cure0)[both].mean():.3f}")

import numpy as np
for t in tables[1:]:
    st=t.set.iloc[0]
    rows = pd.read_csv('output/kaggle/v08e/v1/fresh_rows.csv').set_index('sample') if st=='fresh' else test.set_index('sample')
    col = 'boxes_norm'
    area = t['sample'].map(lambda s: sum((b[2]-b[0])*(b[3]-b[1]) for b in json.loads(rows.loc[s, col])))
    q = pd.qcut(area, 4, labels=['Q1 small','Q2','Q3','Q4 large'])
    cc = t.cure0.isin(['imgL','imgR'])
    g = pd.DataFrame({'q':q,'commit':cc,'ok':(t.cure0==t.gt_half),'label':t['sample'].map(pq[pq.set==st].drop_duplicates('sample').set_index('sample').label)})
    print(st, g.groupby('q',observed=True).apply(lambda x: pd.Series({'n':len(x),'commit':x.commit.mean(),'correct|commit':x.ok[x.commit].mean()})).round(3).to_string())
    lab = g.groupby('label').apply(lambda x: pd.Series({'n':len(x),'correct|commit':x.ok[x.commit].mean()})).sort_values('n',ascending=False).head(8).round(3)
    print(lab.to_string())
