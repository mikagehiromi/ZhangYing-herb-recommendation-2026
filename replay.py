"""Rebuild A and B_final from frozen ranking features and stability votes."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, json, sys
import numpy as np

root = Path(__file__).resolve().parent
data = Path(sys.argv[1])
def read(name):
    with (data / (name+'.csv')).open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)

sig = {int(r['user_id']):tuple(sorted(json.loads(r['symptom_ids']))) for r in read('user_features')}
test = {int(r['user_id']) for r in read('test')}
rx = defaultdict(set)
for r in read('train_interactions'):
    rx[int(r['user_id'])].add(int(r['item_id']))
assert not test.intersection(rx)
support = defaultdict(set)
for uid, herbs in rx.items():
    support[sig[uid]].add(tuple(sorted(herbs)))
raw = Counter(h for herbs in rx.values() for h in herbs)
unique = Counter(h for group in support.values() for herbs in group for h in herbs)
a = dict(np.load(root/'features.npz'))
v = dict(np.load(root/'votes.npz'))
ids = a['ids']
assert np.array_equal(ids,v['ids']) and set(ids)==test and len(ids)==6753
pred = np.take_along_axis(a['ref'], np.load(root/'order.npy'), 1)
def rank(score):
    return np.take_along_axis(a['ix'],np.argsort(-score,axis=1,kind='stable')[:,:5],1)
def save(tag, expected):
    path = root/(tag+'.csv')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['user_id','item_ids'])
        for i,row in zip(ids,pred):
            assert len(set(row))==5 and min(row)>=0 and max(row)<805
            w.writerow([i,json.dumps(row.tolist(),separators=(',',':'))])
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    print(tag,digest)
    assert digest==expected

multi=rank(a['score']+.15*(.5*a['dev']+.5*a['multi']))
for j,i in enumerate(ids):
    if (a['ok'][j] and a['L'][j]>=3 and a['ex'][j]<=4
        and len(support[sig[i]])==1 and len(set(multi[j])-set(pred[j]))==1):
        pred[j]=multi[j]
save('A','2551517dfc50dbb50bd2064b7b8b579e9f31628eea7c899d59d892a7bc886086')
single=rank(a['score']+.30*(.5*(a['safe']-a['local'])-.5*a['contrast']))
changes=[]
for j,q,vote in zip(v['j'],v['p'],v['vote']):
    assert a['ok'][j] and a['L'][j]==1 and a['N'][j]>0 and a['ex'][j]<=6
    assert set(q)==set(single[j])
    plus,=set(q)-set(pred[j])
    minus,=set(pred[j])-set(q)
    if vote>=3 and raw[plus]>raw[minus] and unique[plus]>unique[minus]:
        pred[j]=q
        changes.append(sig[ids[j]])
print(len(changes),len(set(changes)),max(Counter(changes).values()))
save('B_final','fd19ef99f1f5bb63e2a00332885d2a80e65a20bb548826cd1476a515dd151884')

