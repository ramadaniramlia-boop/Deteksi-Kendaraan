"""Regional anonymization only. No recognition or plate text extraction."""
import math
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

def clamp_box(box, width, height, pad=0.0):
    x1,y1,x2,y2=map(float,box)
    dx=(x2-x1)*pad; dy=(y2-y1)*pad
    return (max(0,min(width,math.floor(x1-dx))),max(0,min(height,math.floor(y1-dy))),
            max(0,min(width,math.ceil(x2+dx))),max(0,min(height,math.ceil(y2+dy))))

def blur_region(image, box):
    """Only mutate the supplied rectangle, not any surrounding pixels."""
    x1,y1,x2,y2=clamp_box(box,image.shape[1],image.shape[0])
    if x2<=x1 or y2<=y1: return
    roi=image[y1:y2,x1:x2]; h,w=roi.shape[:2]
    # Strong downsampling and blur even for a tiny plate.
    tiny=cv2.resize(roi,(max(1,min(4,w//12)),max(1,min(3,h//12))),interpolation=cv2.INTER_AREA)
    pixel=cv2.resize(tiny,(w,h),interpolation=cv2.INTER_LINEAR)
    k=max(3, int(max(w,h)*.45)|1)
    image[y1:y2,x1:x2]=cv2.GaussianBlur(pixel,(k,k),0)

def letterbox(image, size):
    h,w=image.shape[:2]; th,tw=size
    scale=min(tw/w,th/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    left=(tw-nw)//2; top=(th-nh)//2
    canvas=np.full((th,tw,3),114,np.uint8)
    canvas[top:top+nh,left:left+nw]=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)
    rgb=cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2,0,1)[None],dtype=np.float32)/255,scale,left,top

class PlateDetector:
    """YOLOv8 one-class raw ONNX output, xywh center + confidence."""
    def __init__(self,path,threshold=.22):
        opts=ort.SessionOptions(); opts.intra_op_num_threads=2; opts.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        inp=self.net.get_inputs()[0]
        self.input=inp.name
        self.shape=tuple(d if isinstance(d,int) and d>0 else 640 for d in inp.shape[-2:])
        self.threshold=threshold
    def detect(self,image):
        if min(image.shape[:2])<3:return []
        tensor,s,left,top=letterbox(image,self.shape)
        y=np.asarray(self.net.run(None,{self.input:tensor})[0])
        if y.ndim==3 and y.shape[0]==1: y=y[0]
        if y.ndim!=2:raise RuntimeError(f'Format model plat tidak didukung: {y.shape}')
        if y.shape[0]==5:y=y.T
        if y.shape[1]!=5:raise RuntimeError(f'Model plat harus mengeluarkan satu kelas: {y.shape}')
        y=y[np.isfinite(y).all(axis=1)&(y[:,4]>=self.threshold)]
        if len(y)==0:return []
        boxes=[]; scores=[]
        for cx,cy,bw,bh,conf in y:
            x1,y1,x2,y2=clamp_box(((cx-bw/2-left)/s,(cy-bh/2-top)/s,(cx+bw/2-left)/s,(cy+bh/2-top)/s),image.shape[1],image.shape[0])
            if x2-x1>=2 and y2-y1>=2:
                boxes.append([x1,y1,x2-x1,y2-y1]);scores.append(float(conf))
        if not boxes:return []
        keep=cv2.dnn.NMSBoxes(boxes,scores,self.threshold,.45)
        return [(boxes[i][0],boxes[i][1],boxes[i][0]+boxes[i][2],boxes[i][1]+boxes[i][3]) for i in np.asarray(keep).reshape(-1).astype(int)]

class FaceDetector:
    def __init__(self,path,threshold=.60):
        self.det=cv2.FaceDetectorYN.create(str(path),'',(320,320),threshold,.3,500)
    def detect(self,image):
        h,w=image.shape[:2]
        if min(w,h)<6:return []
        # Magnify small riders without resizing the original video.
        s=min(3.0,640/max(w,h)); s=max(.1,s)
        nw,nh=max(16,round(w*s)),max(16,round(h*s))
        resized=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)
        self.det.setInputSize((nw,nh))
        _,faces=self.det.detect(resized)
        if faces is None:return []
        return [clamp_box((x/(nw/w),y/(nh/h),(x+bw)/(nw/w),(y+bh)/(nh/h)),w,h) for x,y,bw,bh,*_ in faces]

def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-x*y
    return x*y/union if union else 0

def deduplicate(boxes,threshold=.50):
    kept=[]
    for b in sorted(boxes,key=lambda b:(b[2]-b[0])*(b[3]-b[1]),reverse=True):
        if not any(iou(b,k)>threshold for k in kept):kept.append(b)
    return kept

class PrivacyFilter:
    def __init__(self,model_dir,face=True,plate=True,extra_scan=True):
        self.face=FaceDetector(Path(model_dir)/'face_yunet.onnx') if face else None
        self.plate=PlateDetector(Path(model_dir)/'license_plate.onnx') if plate else None
        self.extra_scan=extra_scan
    def apply(self,image,vehicles):
        """Detect boxes from original pixels, then redact only selected regions.
        vehicles: iterable of (x1,y1,x2,y2,class_name).
        Extra scan uses full-frame tiles, helping find missed small vehicles.
        """
        h,w=image.shape[:2]
        regions={'Wajah':[],'Plat':[]}
        def scan(box,face=True,plate=True):
            x1,y1,x2,y2=clamp_box(box,w,h)
            if min(x2-x1,y2-y1)<6:return
            crop=image[y1:y2,x1:x2]
            for label,det,active,pad in [('Wajah',self.face,face,.25),('Plat',self.plate,plate,.18)]:
                if det is None or not active:continue
                for a,b,c,d in det.detect(crop):
                    # Add border around identity, not around whole vehicle.
                    r=clamp_box((x1+a,y1+b,x1+c,y1+d),w,h,pad)
                    if r[2]>r[0] and r[3]>r[1]:regions[label].append(r)
        vehicle_boxes=[]
        for x1,y1,x2,y2,cls in vehicles:
            if min(x2-x1,y2-y1)<8:continue
            box=clamp_box((x1,y1,x2,y2),w,h,.08)
            if any(iou(box,b)>.80 for b in vehicle_boxes):continue
            vehicle_boxes.append(box)
            # Per-vehicle crop improves detection of tiny faces and plates.
            scan(box)
        if self.extra_scan or not vehicle_boxes:
            # Four tiles with overlap, useful when vehicle detector misses a road user.
            # No global blur is used; only detected face/plate boxes below.
            for y0,y1 in [(0,round(h*.58)),(round(h*.42),h)]:
                for x0,x1 in [(0,round(w*.58)),(round(w*.42),w)]:
                    scan((x0,y0,x1,y1))
        regions={k:deduplicate(v) for k,v in regions.items()}
        out=image.copy()
        for boxes in regions.values():
            for box in boxes: blur_region(out,box)
        return out,regions
