"""UHO Traffic Analytics v2 — local research dashboard."""
import html, hashlib, json, math, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import cv2
import pyarrow
from pipeline import ROOT,CFG,META,video_info,run_pipeline
from evaluation import evaluate

st.set_page_config(page_title='Traffic Analytics | UHO',page_icon='🚦',layout='wide',initial_sidebar_state='expanded')
st.markdown("""
<style>
:root{--navy:#132d49;--blue:#2463eb;--muted:#64748b;}
.stApp{background:#fff;color:#132d49}
[data-testid="stSidebar"]{background:#f1f5f9;border-right:1px solid #dbe4ef}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.7rem}
[data-testid="stSidebar"] .stRadio [role=radiogroup]{gap:8px}
[data-testid="stSidebar"] .stRadio label{background:#fff;border:1px solid #e1e7ef;border-radius:11px;padding:10px 12px;width:100%}
[data-testid="stSidebar"] .stRadio label:has(input:checked){background:#e0edff;border-color:#9ac4ff;font-weight:700}
.block-container{padding:2rem 2.5rem 3rem;max-width:1480px}
[data-testid="stHeader"]{background:rgba(255,255,255,.92)} [data-testid="stAppDeployButton"],.stAppDeployButton{display:none}
h1,h2,h3{letter-spacing:-0.035em;color:#173451}
.stButton>button[kind="primary"]{border-radius:10px;background:#2463eb;border:none;font-weight:700;min-height:45px}
.stButton>button[kind="primary"]:hover:not(:disabled){background:#164ec9}.stButton>button[kind="primary"]:disabled{background:#d6e5f8;color:#71849c;border:1px solid #ccd9eb}
.stDownloadButton button{border-color:#b6c9e1;background:#f0f6ff;color:#174899;border-radius:10px;font-weight:600}
[data-testid="stFileUploaderDropzone"]{background:#f4f8ff;border:1px dashed #9db8e4;border-radius:12px}
.hero{position:relative;overflow:hidden;border-radius:20px;padding:29px 32px;margin:6px 0 22px;color:#fff;background:linear-gradient(112deg,#0e2b52 0%,#1956ba 67%,#167faf 100%);box-shadow:0 10px 30px #1b4e9b20}
.hero:after{content:"";position:absolute;width:280px;height:280px;right:-78px;top:-94px;border:40px solid #ffffff12;border-radius:100%;pointer-events:none}
.hero-kicker{font-size:.72rem;font-weight:750;letter-spacing:1.8px;color:#c2dcfd}
.hero h1{color:white;margin:6px 0;font-size:2.2rem;letter-spacing:-1px;line-height:1.1}
.hero p{margin:9px 0 0;color:#e0efff;font-size:.97rem;max-width:720px}
.hero-tags{display:flex;flex-wrap:wrap;gap:8px;margin-top:17px}
.hero-tags span{border:1px solid #ffffff3b;color:#fff;background:#ffffff17;border-radius:7px;padding:5px 10px;font-size:.75rem;font-weight:600}
.brand{display:flex;align-items:center;gap:12px;margin-top:7px;margin-bottom:13px}
.brand-icon{background:#2463eb;color:white;border-radius:13px;font-size:24px;display:grid;place-items:center;width:48px;height:48px;box-shadow:0 5px 12px #2463eb33}
.brand-txt{font-size:1.03rem;line-height:1.2;font-weight:800;color:#173451}
.brand-sub{font-size:.72rem;color:#63768e;font-weight:500;letter-spacing:.4px}
.metric-card{--a:#2463eb;--bg:#eff6ff;margin-bottom:12px;background:linear-gradient(145deg,var(--bg),white);border:1px solid #e0e8f1;border-top:3px solid var(--a);border-radius:14px;padding:15px 16px 17px;min-height:133px;box-shadow:0 5px 16px #1734510a}
.metric-card.teal{--a:#0c9577;--bg:#e7fbf4}.metric-card.amber{--a:#dc7d18;--bg:#fff4e2}.metric-card.violet{--a:#8154d6;--bg:#f4edff}.metric-top{display:flex;align-items:center;gap:9px;color:#4d637b;font-size:.82rem;font-weight:650;line-height:1.25}
.metric-icon{width:35px;height:35px;background:white;border:1px solid #e1eaf5;border-radius:10px;display:grid;place-items:center;font-size:19px;flex-shrink:0}
.metric-value{font-size:2rem;font-weight:800;color:var(--a);line-height:1.1;margin-top:12px;letter-spacing:-1px}
.metric-detail{font-size:.75rem;color:#63768e;margin-top:6px}
.section-caption{font-size:.83rem;color:#60748b;margin-top:-8px;margin-bottom:12px}
.panel{border:1px solid #dce6f2;border-radius:14px;background:#fff;padding:19px 20px;box-shadow:0 4px 16px #17345108;margin-bottom:10px}
.flow{display:flex;gap:10px;flex-wrap:wrap}
.flow-item{background:#f3f7ff;border:1px solid #dce8fa;padding:12px 14px;border-radius:10px;flex:1;min-width:130px;color:#1e467d;font-weight:700;font-size:.87rem}
.flow-item small{display:block;color:#617c9c;font-weight:400;margin-top:6px;font-size:.74rem}
.pill{display:inline-block;font-size:.73rem;font-weight:700;background:#e7f7f1;color:#0b795a;padding:5px 9px;border-radius:8px;line-height:1.3}
.status-card{border:1px solid #d5e4f4;background:#fff;border-radius:11px;padding:12px 14px;color:#46617f;font-size:.82rem;margin:10px 0}
.status-card strong{display:block;color:#1e467d;font-size:.87rem;margin-bottom:4px}
@media(max-width:800px){.block-container{padding:1.3rem 1rem}.hero{padding:20px}.hero h1{font-size:1.7rem}.metric-value{font-size:1.7rem}}
</style>
""",unsafe_allow_html=True)

def esc(v): return html.escape(str(v))
def metric(col,label,value,icon,color,bg,detail):
    theme={"#0c9577":"teal","#dc7d18":"amber","#8154d6":"violet"}.get(color,"blue")
    col.markdown(f'<div class="metric-card {theme}"><div class="metric-top"><span class="metric-icon">{esc(icon)}</span>{esc(label)}</div><div class="metric-value">{esc(value)}</div><div class="metric-detail">{esc(detail)}</div></div>',unsafe_allow_html=True)
def fmt(v):return f'{int(v):,}'.replace(',','.') if v is not None else '—'
def pct(v):return f'{v:.2f}%' if np.isfinite(v) else 'N/A'
def csv(df):return df.to_csv(index=False).encode('utf-8-sig')
def heading(title,caption=''):
    st.subheader(title)
    if caption:st.markdown(f'<div class="section-caption">{esc(caption)}</div>',unsafe_allow_html=True)
@st.cache_resource(show_spinner=False)
def get_device():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    except Exception:
        return 'PyTorch belum siap'
def hero(title,subtitle):
    st.markdown(f'<div class="hero"><div class="hero-kicker">UNIVERSITAS HALU OLEO · TRAFFIC RESEARCH</div><h1>{esc(title)}</h1><p>{esc(subtitle)}</p><div class="hero-tags"><span>YOLOv8m Fine-Tuned</span><span>ByteTrack Stabil</span><span>HD · Blur Lokal</span></div></div>',unsafe_allow_html=True)
def kpis(r):
    ev=r['events'] if r else None
    items=[('Total perlintasan',len(ev) if r else None,'↗','#2463eb','#edf4ff','Per ID yang melewati garis'),
           ('Motor',int((ev.class_name=='Motor').sum()) if r else None,'🏍️','#0c9577','#e7fbf4','Kendaraan roda dua'),
           ('Mobil',int((ev.class_name=='Mobil').sum()) if r else None,'🚘','#dc7d18','#fff4e2','Kendaraan roda empat'),
           ('Frame dianalisis',r['hi']-r['lo']+1 if r else None,'🎞️','#8154d6','#f4edff','Frame aktual dalam cakupan')]
    for c,(l,v,i,a,b,d) in zip(st.columns(4),items):metric(c,l,fmt(v),i,a,b,d)
def chart_style(fig,height=330):
    fig.update_layout(height=height,margin=dict(l=14,r=14,t=15,b=12),font=dict(family='Arial',color='#38536e',size=12),paper_bgcolor='white',plot_bgcolor='white',legend=dict(orientation='h',y=-.15,x=0))
    fig.update_xaxes(showgrid=False);fig.update_yaxes(gridcolor='#edf2f8',zerolinecolor='#dce6f2')
    return fig
def results_dashboard(r):
    kpis(r)
    if not r:
        st.markdown('<div class="panel"><h3>Mulai analisis pertama Anda</h3><p>Unggah rekaman asli di menu Analisis Video. Hasil deteksi, perlintasan, visualisasi, dan laporan tampil setelah proses selesai.</p><div class="flow"><div class="flow-item">🎬 Upload video<small>Video asli atau video baru</small></div><div class="flow-item">🔍 YOLOv8m<small>Deteksi motor dan mobil</small></div><div class="flow-item">🛣️ ByteTrack<small>ID dan perlintasan</small></div><div class="flow-item">🛡️ Blur lokal<small>Wajah dan nomor plat</small></div></div></div>',unsafe_allow_html=True)
        return
    ev=r['events'];st.caption(f"Cakupan: {r['scope']} · {r['w']} × {r['h']} piksel · {r['fps']:.2f} FPS rata-rata · frame {r['lo']:,}–{r['hi']:,} · {r['seconds']/60:.1f} menit")
    st.markdown('### Ringkasan perlintasan')
    left,right=st.columns([1,1.35],gap='medium')
    counts=ev.class_name.value_counts().reindex(['Motor','Mobil'],fill_value=0)
    with left:
        with st.container(border=True):
            heading('Komposisi kendaraan','Jumlah perlintasan berdasarkan kelas')
            if counts.sum():
                fig=go.Figure(go.Pie(labels=counts.index,values=counts.values,hole=.66,marker=dict(colors=['#0c9577','#f59e0b']),textinfo='percent',sort=False))
                fig.add_annotation(text=f'<b>{fmt(counts.sum())}</b><br>Total',x=.5,y=.5,showarrow=False,font_size=19)
                st.plotly_chart(chart_style(fig),use_container_width=True)
            else:st.info('Belum ada kendaraan melintasi garis.')
    with right:
        with st.container(border=True):
            heading('Perlintasan per arah','Arah A = negatif → positif; Arah B = positif → negatif')
            by=ev.groupby(['class_name','direction']).size().reindex(pd.MultiIndex.from_product([['Motor','Mobil'],['Arah A','Arah B']],names=['class_name','direction']),fill_value=0).reset_index(name='Jumlah')
            if by.Jumlah.sum():
                fig=px.bar(by,x='direction',y='Jumlah',color='class_name',barmode='group',color_discrete_map={'Motor':'#11a98a','Mobil':'#f59e0b'},text='Jumlah',labels={'direction':'Arah','class_name':'Kelas'})
                fig.update_yaxes(rangemode='tozero',dtick=1 if by.Jumlah.max()<10 else None)
                st.plotly_chart(chart_style(fig),use_container_width=True)
            else:st.info('Arah A: 0 perlintasan · Arah B: 0 perlintasan.')
    with st.container(border=True):
        heading('Tren kumulatif','Waktu relatif terhadap awal cakupan video')
        if len(ev):
            fig=go.Figure()
            for cls,color in [('Motor','#0c9577'),('Mobil','#f59e0b')]:
                z=ev[ev.class_name==cls].sort_values('frame_confirmed');x=[0]+((z.frame_confirmed-r['lo'])/r['fps']).tolist()
                y=list(range(len(x)));x.append((r['hi']-r['lo']+1)/r['fps']);y.append(y[-1])
                fig.add_trace(go.Scatter(x=x,y=y,name=cls,line=dict(color=color,width=3,shape='hv'),fill='tozeroy',opacity=.78))
            fig.update_xaxes(title='Detik');fig.update_yaxes(title='Perlintasan',rangemode='tozero');st.plotly_chart(chart_style(fig,300),use_container_width=True)
        else:st.info('Tidak ada perlintasan untuk grafik tren.')
    st.markdown('### Proteksi privasi')
    a,b,c=st.columns(3)
    metric(a,'Region wajah',fmt(r['privacy_counts'].get('Wajah',0)),'🛡️','#0c9577','#e7fbf4','Jumlah region per frame, bukan orang unik')
    metric(b,'Region plat',fmt(r['privacy_counts'].get('Plat',0)),'🔒','#8154d6','#f4edff','Jumlah region per frame, bukan plat unik')
    metric(c,'Resolusi ekspor',f"{r['w']}×{r['h']}",'🎥','#2463eb','#edf4ff','Tidak di-downscale')
    with st.expander('Tabel kejadian perlintasan',expanded=False):
        st.dataframe(ev,use_container_width=True,hide_index=True)
def exports(r):
    st.markdown('### 🎬 Video hasil')
    st.warning('Blur otomatis mungkin melewatkan wajah dan plat kecil/tertutup. Tinjau video sebelum dibagikan. Audio sengaja tidak disertakan.')
    if Path(r['video']).is_file():
        st.video(r['video'])
        with open(r['video'],'rb') as f:st.download_button('⬇ Unduh video HD',f,'hasil_hd.mp4','video/mp4',use_container_width=True,key='video_dl')
    else:st.error('File output lokal tidak tersedia. Jalankan analisis ulang.')
    st.markdown('### 📂 Data hasil')
    for col,(name,key) in zip(st.columns(4),[('Counting','events'),('Tracking','tracks'),('Deteksi','detections'),('Log blur','privacy_log')]):
        col.download_button(f'⬇ {name} CSV',csv(r[key]),f'{key}.csv','text/csv',use_container_width=True,key=f'dl_{key}')
    st.caption('Log blur berisi jumlah area terdeteksi per frame, bukan jumlah wajah/plat unik.')

if 'result' not in st.session_state:st.session_state.result=None
if 'evaluation' not in st.session_state:st.session_state.evaluation=None
r=st.session_state.result
with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-icon">🚦</div><div class="brand-txt">UHO Traffic<br><span class="brand-sub">ANALYTICS STUDIO</span></div></div>',unsafe_allow_html=True)
    page=st.radio('Menu utama',['📊 Dashboard','🎬 Analisis Video','📈 Evaluasi MOT','⚙️ Konfigurasi'],label_visibility='collapsed')
    st.markdown('<div class="status-card"><strong><span class="pill">● Model lokal</span></strong>best.pt · YOLOv8m<br>YuNet · wajah<br>YOLOv8n ONNX · plat</div>',unsafe_allow_html=True)
    st.caption('Perangkat inferensi kendaraan')
    st.write(get_device())
    st.caption('V2 · Pengolahan lokal · Tidak ada training ulang')
    if r and st.button('🗑 Hapus hasil sesi',use_container_width=True):
        shutil.rmtree(r['folder'],ignore_errors=True);st.session_state.result=None;st.session_state.evaluation=None;st.rerun()

if page.startswith('📊'):
    hero('Dashboard lalu lintas','Pantau komposisi kendaraan, arah perlintasan, dan hasil analisis lalu lintas kampus dalam satu tampilan.')
    results_dashboard(r)
elif page.startswith('🎬'):
    hero('Analisis video','Deteksi kendaraan, lacak identitas, hitung perlintasan, dan ekspor video tajam dengan blur area identitas.')
    left,right=st.columns([1.2,1],gap='medium')
    with left:
        with st.container(border=True):
            heading('📤 Video sumber','Gunakan video asli — bukan hasil blur versi lama.')
            video=st.file_uploader('Video MP4, MOV, AVI atau MKV',type=['mp4','mov','avi','mkv'],key='source')
            scope=st.radio('Cakupan frame',['Cuplikan 10 detik (cek blur)','Seluruh video','Segmen uji penelitian (3451–6273)'])
            st.caption('Mulai dari cuplikan 10 detik untuk memeriksa blur sebelum memproses seluruh video. Mode uji memerlukan rekaman asli 1920×1080 dengan 6273 frame.')
            if scope.startswith('Segmen'):
                research=st.checkbox('Saya menggunakan video asli penelitian dengan frame yang sama.')
            else:research=True
    with right:
        with st.container(border=True):
            heading('🛡️ Privasi & kualitas','Hanya area wajah dan plat yang terdeteksi diberi blur.')
            extra_scan=st.checkbox('Pemindaian tambahan seluruh area (lebih teliti, lebih lambat)',value=True)
            quality=st.selectbox('Kualitas video H.264',['Sangat tinggi (CRF 17)','Tinggi (CRF 20)','Ukuran lebih ringan (CRF 23)'])
            crf={'Sangat tinggi (CRF 17)':17,'Tinggi (CRF 20)':20,'Ukuran lebih ringan (CRF 23)':23}[quality]
            st.success('Resolusi dan FPS sumber dipertahankan; tidak ada blur seluruh frame.')
            st.caption('Model privasi berjalan di CPU. Deteksi dapat terlewat atau salah; periksa sebelum publikasi.')
    with st.expander('📐 Posisi counting line',expanded=False):
        st.caption('Koordinat relatif terhadap ukuran video. Default mereplikasi (10,900)–(1340,900) pada 1920×1080.')
        defs=[10/1919,900/1079,1340/1919,900/1079]
        coords=[c.number_input(k,min_value=0.,max_value=1.,value=float(v),step=.01,format='%.6f',key=k) for c,k,v in zip(st.columns(4),['X awal','Y awal','X akhir','Y akhir'],defs)]
    with st.container(border=True):
        heading('▶️ Jalankan analisis','Dua tahap: YOLO + ByteTrack, lalu anonimisasi lokal + encoding HD.')
        if st.button('🚀 Mulai analisis',type='primary',use_container_width=True,disabled=video is None or not research):
            stage=st.progress(0,text='Mempersiapkan…');preview=st.empty()
            folder=Path(tempfile.mkdtemp(prefix='uho_v2_'))
            source=folder/('input'+Path(video.name).suffix.lower())
            try:
                source.write_bytes(video.getbuffer())
                def cb(progress,msg,im):
                    stage.progress(min(1.,progress),text=msg)
                    if im is not None:preview.image(im,channels='BGR',caption='Pratinjau frame setelah blur lokal')
                new=run_pipeline(source,folder,'uji' if scope.startswith('Segmen') else ('cuplikan' if scope.startswith('Cuplikan') else 'penuh'),coords,extra_scan,crf,cb)
                source.unlink(missing_ok=True)
                if r:shutil.rmtree(r['folder'],ignore_errors=True)
                st.session_state.result=new;st.session_state.evaluation=None;r=new
                stage.progress(1.,text='Selesai');preview.empty();st.success('Video dan data berhasil dibuat. Lihat hasil di bawah.')
            except Exception as e:
                shutil.rmtree(folder,ignore_errors=True);st.error(f'Analisis gagal: {e}');st.caption('Hasil sebelumnya, jika ada, tidak dihapus.')
    if r:
        kpis(r)
        exports(r)
elif page.startswith('📈'):
    hero('Evaluasi kinerja','Bandingkan prediksi dengan ground truth yang selaras untuk menilai tracking, deteksi, dan jumlah perlintasan.')
    if not r:
        st.info('Analisis video terlebih dahulu, lalu kembali ke menu ini.')
    else:
        with st.container(border=True):
            gt=st.file_uploader('Ground truth MOT (gt.txt / csv, 9 kolom)',type=['txt','csv'],key='gt')
            agree=st.checkbox('Saya memastikan file GT berasal dari video asli, kelas dan penomoran frame selaras.')
            if st.button('📈 Hitung evaluasi',type='primary',disabled=not(gt and agree)):
                with st.spinner('Menghitung evaluasi…'):
                    try:st.session_state.evaluation=evaluate(gt.getvalue(),r,META['deadband'],META['max_cross_gap_frames']);st.success('Evaluasi selesai.')
                    except Exception as e:st.session_state.evaluation=None;st.error(f'Evaluasi gagal: {e}')
        e=st.session_state.evaluation
        if e:
            if gt and hashlib.sha256(gt.getvalue()).hexdigest()!=e['gt_hash']:
                st.warning('GT yang baru dipilih berbeda dari GT hasil evaluasi. Hitung kembali sebelum menggunakan metrik.')
            else:
                m=e['m'];cols=st.columns(3)
                metric(cols[0],'MOTA',pct(m['MOTA (%)']),'🎯','#2463eb','#edf4ff','Akurasi pelacakan multi-objek')
                metric(cols[1],'IDF1',pct(m['IDF1 (%)']),'🆔','#0c9577','#e7fbf4','Konsistensi identitas')
                metric(cols[2],'ID Switch',fmt(m['ID Switch']),'🔁','#dc7d18','#fff4e2','Pergantian ID')
                for title,df,key in [('MOT per kelas',e['mot'],'mot'),('Deteksi: precision, recall, F1',e['det'],'det_metrics'),('Perbandingan jumlah kendaraan',e['counts'],'counts_eval')]:
                    with st.container(border=True):
                        heading(title);st.dataframe(df.round(2),use_container_width=True,hide_index=True)
                        st.download_button('⬇ Unduh CSV',csv(df),f'{key}.csv','text/csv',key=f'eval_{key}')
                st.download_button('⬇ Event MOT lengkap',csv(e['details']),'mot_events.csv','text/csv')
                st.caption('Akurasi jumlah bukan akurasi event individual. N/A jika denominator nol. MOTA dapat negatif; bukan metrik deteksi murni.')
else:
    hero('Konfigurasi & sistem','Parameter penelitian dipertahankan, tahap anonimisasi terpisah dari hasil tracking.')
    a,b=st.columns(2)
    with a:
        with st.container(border=True):
            heading('🎯 Model penelitian');st.dataframe(pd.DataFrame({'Parameter':['Model','Tracker','Confidence deteksi','Raw confidence','Ukuran inferensi','NMS IoU','Eval IoU','Track low/high','Buffer','Match','Deadband','Max gap'],
            'Nilai':['YOLOv8m Fine-Tuned','ByteTrack Stabil',str(CFG['det_conf']),str(META['raw_conf']),str(META['imgsz']),str(META['nms_iou']),str(META['iou_eval']),f"{CFG['tracker']['low']} / {CFG['tracker']['high']}",f"{CFG['tracker']['buffer_seconds']} detik",str(CFG['tracker']['match']),str(META['deadband']),str(META['max_cross_gap_frames'])]}),hide_index=True,use_container_width=True)
    with b:
        with st.container(border=True):
            heading('🛡️ Model anonimisasi');st.write('YuNet (wajah) · YOLOv8n ONNX (plat). Tidak ada OCR, pengenalan identitas, atau upload video ke server eksternal.')
            for name in ['best.pt','face_yunet.onnx','license_plate.onnx']:
                st.write(('✅ ' if (ROOT/'models'/name).is_file() else '❌ ')+name)
            st.write(f'NumPy {np.__version__} · PyArrow {pyarrow.__version__} · OpenCV {cv2.__version__}')
    with st.expander('Metadata asli penelitian'):st.json(META)
