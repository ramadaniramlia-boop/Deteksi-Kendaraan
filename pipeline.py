"""Inference and render pipeline: research tracking independent of privacy."""
import json, math, time, inspect, subprocess
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import numpy as np
import pandas as pd
import cv2
import imageio_ffmpeg
from engine import DET_COLS, count_line_crossings
from privacy import PrivacyFilter

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config/konfigurasi_beku.json').read_text())
META=json.loads((ROOT/'config/metadata_penelitian.json').read_text())
MAPPING={0:'Motor',1:'Mobil'}

def video_info(path):
    c=cv2.VideoCapture(str(path))
    try:
        if not c.isOpened():raise ValueError('Video tidak dapat dibuka.')
        w,h,n=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        fps=float(c.get(cv2.CAP_PROP_FPS))
        if min(w,h,n)<=0 or not math.isfinite(fps) or fps<=0: raise ValueError('Metadata video tidak valid.')
        return dict(w=w,h=h,n=n,fps=fps)
    finally:c.release()

def read_frames(path,lo,hi,w,h,full_count=None):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():cap.release();raise RuntimeError('Gagal membuka video.')
    try:
        for f in range(1,hi+1):
            ok,img=cap.read()
            if not ok:raise RuntimeError(f'Video berakhir sebelum frame {f}; hasil tidak disimpan.')
            if img.shape[:2]!=(h,w):raise RuntimeError('Resolusi video berubah.')
            if f>=lo: yield f,img
        if full_count==hi and cap.read()[0]:raise RuntimeError('Jumlah frame melebihi metadata video.')
    finally:cap.release()

def annotate(img,tracks,p1,p2,counter):
    h,w=img.shape[:2]; scale=max(.65,w/1920)
    thick=max(2,round(2*scale))
    cv2.line(img,p1,p2,(220,50,225),max(3,thick+1),cv2.LINE_AA)
    cv2.putText(img,'COUNTING LINE',(max(2,p1[0]),max(22,p1[1]-10)),cv2.FONT_HERSHEY_SIMPLEX,.55*scale,(220,50,225),thick,cv2.LINE_AA)
    colors={'Motor':(255,140,32),'Mobil':(60,190,20)}
    for r in tracks.itertuples():
        a,b,c,d=map(lambda x:int(round(x)),(r.x1,r.y1,r.x2,r.y2))
        color=colors[r.class_name];cv2.rectangle(img,(a,b),(c,d),color,thick,cv2.LINE_AA)
        cv2.circle(img,(round((a+c)/2),d),max(3,round(4*scale)),(0,220,255),-1)
        text=f'{r.class_name} #{r.track_id}  {r.confidence:.2f}'
        fs=.52*scale; (tw,th),base=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,fs,1)
        x=max(0,min(a,w-tw-8));y=max(th+8,min(b,h-2))
        cv2.rectangle(img,(x,y-th-8),(min(w-1,x+tw+8),y),color,-1)
        cv2.putText(img,text,(x+4,y-4),cv2.FONT_HERSHEY_SIMPLEX,fs,(0,0,0),1,cv2.LINE_AA)
    text=f"Motor {counter['Motor']}   |   Mobil {counter['Mobil']}   |   Total {sum(counter.values())}"
    fs=max(.45,.80*scale); (tw,th),_=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,fs,2)
    cv2.rectangle(img,(10,10),(min(w-1,tw+40),th+35),(25,40,65),-1)
    cv2.putText(img,text,(20,th+22),cv2.FONT_HERSHEY_SIMPLEX,fs,(255,255,255),2,cv2.LINE_AA)

class H264Writer:
    """Lossy high-quality, browser-compatible H.264, same dimensions and average FPS."""
    def __init__(self,path,w,h,fps,crf):
        self.path=Path(path)
        self.error_path=self.path.with_suffix('.ffmpeg.log')
        self.log=self.error_path.open('wb')
        # yuv420p requires even dimensions; yuv444p keeps odd-size input exactly.
        pix='yuv420p' if w%2==0 and h%2==0 else 'yuv444p'
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',f'{fps:.10f}','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf',str(crf),'-pix_fmt',pix,'-movflags','+faststart',str(path)]
        try:self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=self.log,stdout=subprocess.DEVNULL)
        except Exception:self.log.close();raise
    def write(self,img):
        try:self.proc.stdin.write(np.ascontiguousarray(img).tobytes())
        except BrokenPipeError:raise RuntimeError('Encoder H.264 berhenti. Periksa ruang penyimpanan.')
    def close(self,ok=True):
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                try:self.proc.stdin.close()
                except BrokenPipeError:pass
            if not ok and self.proc.poll() is None:self.proc.terminate()
            try:rc=self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:self.proc.kill();rc=self.proc.wait()
        finally:self.log.close()
        if ok and (rc or not self.path.exists() or self.path.stat().st_size==0):
            raise RuntimeError('Ekspor H.264 gagal: '+self.error_path.read_text(errors='replace')[-1000:])
        self.error_path.unlink(missing_ok=True)

def run_pipeline(path,folder,scope,line,extra_scan,crf,callback=lambda *args:None,model_builder=None):
    # Imports kept here to make UI/startup checks possible without torch.
    import torch
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    info=video_info(path);w,h,n,fps=(info[k] for k in ('w','h','n','fps'))
    if scope=='uji':
        if (w,h,n)!=(1920,1080,6273):raise ValueError('Uji penelitian memerlukan video asli 1920×1080 dengan 6273 frame.')
        lo,hi=CFG['test_frames']
    elif scope=='cuplikan':lo,hi=1,min(n,max(1,round(fps*10)))
    else:lo,hi=1,n
    p1=(round(line[0]*(w-1)),round(line[1]*(h-1)));p2=(round(line[2]*(w-1)),round(line[3]*(h-1)))
    if p1==p2:raise ValueError('Titik awal dan akhir garis harus berbeda.')
    t=CFG['tracker']
    args=SimpleNamespace(tracker_type='bytetrack',track_high_thresh=t['high'],track_low_thresh=t['low'],new_track_thresh=t['new'],track_buffer=round(fps*t['buffer_seconds']),match_thresh=t['match'],fuse_score=t['fuse_score'])
    tracker=BYTETracker(args,frame_rate=30) if 'frame_rate' in inspect.signature(BYTETracker).parameters else BYTETracker(args)
    device=0 if torch.cuda.is_available() else 'cpu'
    model=(model_builder or (lambda:YOLO(str(ROOT/'models/best.pt'))))()
    if any(str(model.names[k]).lower()!=v.lower() for k,v in MAPPING.items()):raise ValueError(f'Kelas model salah: {model.names}')
    # Validate privacy models before a long inference.
    privacy=PrivacyFilter(ROOT/'models',extra_scan=extra_scan)
    rows=[];raw=[];ims=[];ids=[];batch=2 if device==0 else 1
    started=time.perf_counter()
    def flush():
        preds=model.predict(ims,classes=[0,1],conf=META['raw_conf'],iou=META['nms_iou'],imgsz=META['imgsz'],max_det=500,device=device,half=device==0,verbose=False)
        if len(preds)!=len(ids):raise RuntimeError('Jumlah keluaran deteksi tidak cocok.')
        for f,r in zip(ids,preds):
            a=r.boxes.data.detach().cpu().numpy().reshape(-1,6) if r.boxes is not None else np.empty((0,6),np.float32)
            for x1,y1,x2,y2,c,k in a:
                if c>=CFG['det_conf']:raw.append((f,-1,MAPPING[int(k)],float(c),float(x1),float(y1),float(x2),float(y2)))
            arr=a[a[:,4]>=t['low']].astype(np.float32)
            out=np.asarray(tracker.update(Boxes(arr,(h,w))))
            if out.size:
                if out.ndim!=2 or out.shape[1]!=8:raise RuntimeError(f'Format ByteTrack berbeda: {out.shape}')
                for x1,y1,x2,y2,tid,c,k,idx in out:
                    if not np.isfinite([x1,y1,x2,y2,tid,c,k]).all() or x2<=x1 or y2<=y1:raise RuntimeError(f'Box tidak valid pada frame {f}.')
                    rows.append((f,int(tid),MAPPING[int(k)],float(c),float(x1),float(y1),float(x2),float(y2)))
        ims.clear();ids.clear()
    callback(0,'Memuat model dan menyiapkan video',None)
    for f,img in read_frames(path,lo,hi,w,h,n):
        ims.append(img);ids.append(f)
        if len(ims)>=batch:flush()
        if (f-lo)%30==0 or f==hi:callback(.48*(f-lo+1)/(hi-lo+1),f'Deteksi dan tracking · frame {f:,}/{hi:,}',None)
    if ims:flush()
    tracks=pd.DataFrame(rows,columns=DET_COLS);detections=pd.DataFrame(raw,columns=DET_COLS)
    if tracks.duplicated(['frame','track_id']).any() or (tracks.track_id<=0).any():raise RuntimeError('ID tracking tidak valid.')
    events=count_line_crossings(tracks,p1,p2,META['deadband'],META['max_cross_gap_frames'])
    # Separate privacy stage never alters detections, tracking or line counting.
    groups={f:g for f,g in tracks.groupby('frame')};det_groups={f:g for f,g in detections.groupby('frame')}
    crossings={f:g for f,g in events.groupby('frame_confirmed')};empty=tracks.iloc[:0]
    counter=Counter();privacy_counts=Counter();privacy_rows=[]
    out=Path(folder)/'hasil_hd.mp4';writer=H264Writer(out,w,h,fps,crf);success=False
    try:
        for f,img in read_frames(path,lo,hi,w,h,n):
            tr=groups.get(f,empty);det=det_groups.get(f,empty)
            vehicles=[(*v[:4],v[4]) for v in pd.concat([tr,det],ignore_index=True)[['x1','y1','x2','y2','class_name']].itertuples(index=False,name=None)]
            clean,regions=privacy.apply(img,vehicles)
            privacy_counts.update({k:len(v) for k,v in regions.items()})
            privacy_rows.append((f,len(regions['Wajah']),len(regions['Plat'])))
            if f in crossings:counter.update(crossings[f].class_name)
            annotate(clean,tr,p1,p2,counter);writer.write(clean)
            if (f-lo)%30==0 or f==hi:
                # Preview only after redaction; downsize screen preview, never the output.
                show=cv2.resize(clean,(min(960,w),max(1,round(h*min(960,w)/w)))) if w>960 else clean
                callback(.48+.52*(f-lo+1)/(hi-lo+1),f'Blur lokal & ekspor HD · frame {f:,}/{hi:,}',show)
        if sum(counter.values())!=len(events):raise RuntimeError('Jumlah events tidak konsisten.')
        success=True
    finally:writer.close(success)
    check=video_info(out)
    if (check['w'],check['h'],check['n'])!=(w,h,hi-lo+1) or abs(check['fps']-fps)>.02:raise RuntimeError('Validasi video ekspor gagal: ukuran atau jumlah frame berbeda.')
    return dict(**info,lo=lo,hi=hi,p1=p1,p2=p2,tracks=tracks,detections=detections,events=events,video=str(out),folder=str(folder),
                privacy_counts=dict(privacy_counts),privacy_log=pd.DataFrame(privacy_rows,columns=['frame','wajah_region','plat_region']),
                seconds=time.perf_counter()-started,scope=scope,quality=crf,extra_scan=extra_scan)
