import numpy as np
import pandas as pd
import motmetrics as mm
from collections import Counter
COUNT_LINE_P1=(10,900)
COUNT_LINE_P2=(1340,900)
COUNT_DEADBAND_PIXELS=8.0
MAX_CROSSING_FRAME_GAP=10
EVAL_IOU_THRESHOLD=.5
DIRECTION_LABELS={"neg_to_pos":"Arah A","pos_to_neg":"Arah B"}
BOX_COLS = ["x1","y1","x2","y2"]
DET_COLS = ["frame","track_id","class_name","confidence",*BOX_COLS]
def xyxy_to_xywh(data):
    b = data[BOX_COLS].to_numpy(dtype=float,copy=True).reshape(-1,4)
    b[:,2:] -= b[:,:2]
    assert (b[:,2:] > 0).all(), "BBox tidak valid"
    return b

MOT_METRICS = ["num_frames","num_objects","num_predictions","num_matches","num_misses",
               "num_false_positives","num_switches","mota","idf1","idtp","idfp","idfn","motp"]
def evaluate_mot(gt_data, pred_data, lo, hi, name="UHO"):
    assert (pred_data.track_id>0).all(), "Evaluasi MOT hanya untuk ID asli ByteTrack"
    assert not pred_data.duplicated(["frame","track_id"]).any()
    g_groups={int(k):v for k,v in gt_data.groupby("frame")}
    p_groups={int(k):v for k,v in pred_data.groupby("frame")}
    acc=mm.MOTAccumulator(auto_id=False)
    for f in range(lo,hi+1):
        g=g_groups.get(f,gt_data.iloc[:0])
        p=p_groups.get(f,pred_data.iloc[:0])
        # FIX UTAMA: mm.distances.iou_matrix membutuhkan LTWH (x, y, width, height).
        distances=mm.distances.iou_matrix(xyxy_to_xywh(g),xyxy_to_xywh(p),max_iou=1-EVAL_IOU_THRESHOLD)
        if len(g) and len(p):
            distances[g.class_name.to_numpy()[:,None]!=p.class_name.to_numpy()[None,:]]=np.nan
        acc.update(g.track_id.astype(int).tolist(),p.track_id.astype(int).tolist(),distances,frameid=f)
    summary=mm.metrics.create().compute(acc,metrics=MOT_METRICS,name=name)
    if summary.iloc[0].num_objects:
        r=summary.iloc[0]
        check=1-(r.num_misses+r.num_false_positives+r.num_switches)/r.num_objects
        assert np.isclose(r.mota,check)
    events=acc.mot_events.reset_index()
    return summary,events

def mot_row(summary):
    s=summary.iloc[0]
    return {"MOTA (%)":100*s.mota,"IDF1 (%)":100*s.idf1,"ID Switch":int(s.num_switches),
            "FN MOT":int(s.num_misses),"FP MOT":int(s.num_false_positives),
            "GT anotasi":int(s.num_objects),"IDTP":int(s.idtp),"IDFP":int(s.idfp),"IDFN":int(s.idfn),
            "MOTP IoU (%)":100*(1-s.motp) if np.isfinite(s.motp) else np.nan}
CROSS_COLS=["frame","frame_float","frame_confirmed","track_id","class_name","direction","cross_x","cross_y"]
def count_line_crossings(data, line_p1=COUNT_LINE_P1, line_p2=COUNT_LINE_P2, deadband=COUNT_DEADBAND_PIXELS, max_gap=MAX_CROSSING_FRAME_GAP):
    a=np.asarray(line_p1,dtype=float); b=np.asarray(line_p2,dtype=float)
    v=b-a; norm=np.linalg.norm(v)
    if norm==0: raise ValueError("Garis tidak boleh memiliki panjang nol")
    def signed(pt): return (v[0]*(pt[1]-a[1])-v[1]*(pt[0]-a[0]))/norm
    out=[]
    for track_id,track in data.groupby("track_id"):
        anchor=None; last_frame=None; votes=Counter()
        for r in track.sort_values("frame").itertuples():
            f=int(r.frame); point=np.array([(r.x1+r.x2)/2,r.y2],float)
            votes[r.class_name]+=1
            if last_frame is not None and f-last_frame>max_gap: anchor=None
            last_frame=f
            d=signed(point)
            if abs(d)<deadband: continue
            side=1 if d>0 else -1
            if anchor is not None:
                old_f,old_pt,old_d,old_side=anchor
                if side!=old_side:
                    alpha=old_d/(old_d-d)
                    intersection=old_pt+alpha*(point-old_pt)
                    u=float(np.dot(intersection-a,v)/np.dot(v,v))
                    if 0<=u<=1:
                        f_float=old_f+alpha*(f-old_f)
                        out.append(dict(frame=int(round(f_float)),frame_float=float(f_float),frame_confirmed=f,
                            track_id=int(track_id),class_name=votes.most_common(1)[0][0],
                            direction=DIRECTION_LABELS["neg_to_pos" if side>0 else "pos_to_neg"],
                            cross_x=float(intersection[0]),cross_y=float(intersection[1])))
                        break
            anchor=(f,point,d,side)
    return pd.DataFrame(out,columns=CROSS_COLS).sort_values("frame").reset_index(drop=True)

