import hashlib
import io
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from engine import evaluate_mot,mot_row,count_line_crossings,BOX_COLS

def validate_gt(content,result):
    g=pd.read_csv(io.BytesIO(content),header=None)
    if g.shape[1]!=9:raise ValueError('GT harus berisi 9 kolom MOT.')
    g.columns=['frame','track_id','x','y','w','h','confidence','class_id','visibility']
    g=g.apply(pd.to_numeric,errors='raise')
    if g.empty or not np.isfinite(g.to_numpy()).all():raise ValueError('GT kosong atau mengandung angka tidak valid.')
    if (g[['frame','track_id','class_id']]%1!=0).any().any():raise ValueError('Frame, ID dan kelas harus bilangan bulat.')
    for c in ['frame','track_id','class_id']:g[c]=g[c].astype(int)
    if (g.track_id<=0).any() or g.duplicated(['frame','track_id']).any():raise ValueError('GT berisi ID tidak valid atau duplikat.')
    if (g.confidence!=1).any():raise ValueError('Versi penelitian ini mengharuskan confidence GT = 1.')
    if g.frame.min()!=1 or g.frame.max()!=result['n']:raise ValueError('Rentang frame GT tidak cocok dengan metadata video.')
    g['class_name']=g.class_id.map({1:'Motor',2:'Mobil'})
    if g.class_name.isna().any() or g.groupby('track_id').class_id.nunique().max()!=1:raise ValueError('Kelas GT tidak sesuai (1=Motor, 2=Mobil) atau berubah pada satu ID.')
    g['x1']=g.x;g['y1']=g.y;g['x2']=g.x+g.w;g['y2']=g.y+g.h
    if not ((g.w>0)&(g.h>0)&(g.x>=0)&(g.y>=0)&(g.x2<=result['w']+1e-6)&(g.y2<=result['h']+1e-6)).all():raise ValueError('Koordinat bbox GT di luar resolusi video.')
    return g[g.frame.between(result['lo'],result['hi'])].copy()

def detection_scores(g,p,lo,hi,th=.5):
    gg={k:v for k,v in g.groupby('frame')};pp={k:v for k,v in p.groupby('frame')}
    rows=[]
    for cls in ['Motor','Mobil']:
        tp=fp=fn=0
        for f in range(lo,hi+1):
            a=gg.get(f,g.iloc[:0]);b=pp.get(f,p.iloc[:0]);a=a[a.class_name==cls][BOX_COLS].to_numpy(float);b=b[b.class_name==cls][BOX_COLS].to_numpy(float)
            n=len(a);m=len(b)
            matched=0
            if n and m:
                inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(axis=2)
                union=(a[:,2:]-a[:,:2]).prod(axis=1)[:,None]+(b[:,2:]-b[:,:2]).prod(axis=1)[None,:]-inter
                iou=inter/np.maximum(union,1e-9)
                # Prioritize number of valid matches, then IoU.
                valid=iou>=th; cost=np.where(valid,1-iou,1e6)
                ii,jj=linear_sum_assignment(cost);matched=int(valid[ii,jj].sum())
            tp+=matched;fp+=m-matched;fn+=n-matched
        rows.append(dict(Kelas=cls,TP=tp,FP=fp,FN=fn))
    rows.append(dict(Kelas='Keseluruhan',**{k:sum(x[k] for x in rows) for k in ['TP','FP','FN']}))
    for r in rows:
        t,f,n=r['TP'],r['FP'],r['FN']
        r['Precision (%)']=100*t/(t+f) if t+f else np.nan
        r['Recall (%)']=100*t/(t+n) if t+n else np.nan
        r['F1 (%)']=100*2*t/(2*t+f+n) if 2*t+f+n else np.nan
    return pd.DataFrame(rows)

def evaluate(content,result,deadband,max_gap):
    g=validate_gt(content,result);p=result['tracks'];lo,hi=result['lo'],result['hi']
    overall,events=evaluate_mot(g,p,lo,hi);m=mot_row(overall)
    mot=[]
    for cls in ['Motor','Mobil']:
        s,_=evaluate_mot(g[g.class_name==cls],p[p.class_name==cls],lo,hi,cls)
        mot.append({'Kelas':cls,**mot_row(s)})
    mot.append({'Kelas':'Keseluruhan',**m})
    gcross=count_line_crossings(g,result['p1'],result['p2'],deadband,max_gap)
    pcross=result['events'];rows=[]
    for cls in ['Motor','Mobil']:
        for d in ['Arah A','Arah B']:
            a=int(((gcross.class_name==cls)&(gcross.direction==d)).sum());b=int(((pcross.class_name==cls)&(pcross.direction==d)).sum())
            rows.append({'Kelas':cls,'Arah':d,'GT':a,'Prediksi':b,'Akurasi jumlah (%)':100*max(0,1-abs(b-a)/a) if a else np.nan})
    a,b=len(gcross),len(pcross);rows.append({'Kelas':'Total','Arah':'Semua','GT':a,'Prediksi':b,'Akurasi jumlah (%)':100*max(0,1-abs(b-a)/a) if a else np.nan})
    return dict(m=m,mot=pd.DataFrame(mot),details=events,det=detection_scores(g,result['detections'],lo,hi),counts=pd.DataFrame(rows),gt_hash=hashlib.sha256(content).hexdigest())
