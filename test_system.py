"""Local repeatable smoke tests. Does not use user's video or ground truth."""
from pathlib import Path
import tempfile
import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
from engine import DET_COLS,count_line_crossings
from evaluation import evaluate
from pipeline import ROOT,video_info,H264Writer
from privacy import PrivacyFilter,blur_region
def main():
    rng=np.random.default_rng(3)
    img=rng.integers(0,256,(120,180,3),dtype=np.uint8);clean=img.copy()
    blur_region(clean,(30,20,80,48))
    mask=np.ones(img.shape[:2],bool);mask[20:48,30:80]=False
    assert np.array_equal(clean[mask],img[mask]),'Pixels outside blur ROI changed'
    assert not np.array_equal(clean[~mask],img[~mask])
    p=PrivacyFilter(ROOT/'models',extra_scan=False)
    class Stub:
        def __init__(self,box):self.box=box
        def detect(self,im):return [self.box]
    # Validate both face and plate ROI mapping and non-region equality.
    p.face=Stub((12,12,23,25));p.plate=Stub((40,50,65,60));clean,regions=p.apply(img,[(10,10,100,100,'Motor')])
    mask=np.ones(img.shape[:2],bool)
    for boxes in regions.values():
        for x1,y1,x2,y2 in boxes:mask[y1:y2,x1:x2]=False
    assert len(regions['Wajah'])==len(regions['Plat'])==1
    assert np.array_equal(clean[mask],img[mask])
    assert not np.array_equal(clean[~mask],img[~mask])
    print('PASS: face/plate ROI and untouched pixels outside redaction')
    tracks=pd.DataFrame([(1,1,'Motor',.9,40,20,60,40),(2,1,'Motor',.9,40,50,60,70)],columns=DET_COLS)
    ev=count_line_crossings(tracks,(0,55),(170,55),8,10)
    assert len(ev)==1 and ev.iloc[0].direction=='Arah A'
    g=b'1,1,40,20,20,20,1,1,1\n2,1,40,50,20,20,1,1,1\n'
    r=dict(tracks=tracks,detections=tracks.copy(),events=ev,lo=1,hi=2,n=2,w=180,h=120,p1=(0,55),p2=(170,55))
    e=evaluate(g,r,8,10)
    assert e['m']['MOTA (%)']==100 and e['m']['IDF1 (%)']==100 and e['m']['ID Switch']==0
    assert e['det'].iloc[-1]['F1 (%)']==100 and e['counts'].iloc[-1]['Akurasi jumlah (%)']==100
    assert pa.Table.from_pandas(e['mot']).num_rows==3
    print('PASS: MOTA / IDF1 / IDSW / counting / Arrow table')
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)/'test.mp4'
        writer=H264Writer(dest,180,120,25,17)
        success=False
        try:
            for _ in range(3):writer.write(clean)
            success=True
        finally:writer.close(success)
        result=video_info(dest)
        assert (result['w'],result['h'],result['n'],result['fps'])==(180,120,3,25)
    print('PASS: H.264 native-resolution video and frames')
if __name__=='__main__':main()
