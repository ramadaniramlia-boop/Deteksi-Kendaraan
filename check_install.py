from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pyarrow as pa
import cv2, torch, torchvision, streamlit, motmetrics, onnxruntime
from ultralytics import YOLO
from privacy import PrivacyFilter
from importlib.metadata import version
from pipeline import ROOT
expected={'numpy':'1.26.4','pyarrow':'17.0.0','streamlit':'1.41.1','ultralytics':'8.3.161','opencv-python':'4.11.0.86'}
for name,ver in expected.items():
    assert version(name)==ver, f'{name}: diharapkan {ver}, ditemukan {version(name)}'
print('NumPy/PyArrow OK:',pa.Table.from_pandas(pd.DataFrame({'test':[1,2]})).num_rows)
hashes={'best.pt':'630a612796ae61480b89a16a2099ccaed92c2de65719f8f6c025b4e78635f43a',
        'face_yunet.onnx':'8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4',
        'license_plate.onnx':'85d236280a1301ad98907947d284951dd2b20c23a6786ff50f7e6a8ec515bd50'}
for name,sha in hashes.items():
    p=ROOT/'models'/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha,f'Model {name} rusak/berbeda! Ekstrak paket kembali.'
model=YOLO(str(ROOT/'models/best.pt'))
assert model.names=={0:'Motor',1:'Mobil'},f'Pemetaan model salah: {model.names}'
f=PrivacyFilter(ROOT/'models',extra_scan=False)
f.apply(np.zeros((120,180,3),dtype=np.uint8),[(10,10,100,100,'Motor')])
print('Model YOLO, YuNet dan ONNX berhasil dimuat. Perangkat:',('GPU CUDA' if torch.cuda.is_available() else 'CPU'))
print('Pemeriksaan instalasi BERHASIL.')
