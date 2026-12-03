import os,subprocess,tempfile,hashlib,threading,json
import numpy as np
from fastapi import FastAPI,Request,HTTPException
from fastapi.responses import Response,JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import synth_ka as KA, synth_fr as FR
from synth_ka import hid
M='/opt/natia';MF='/opt/siwis'
KEY=os.environ.get('TTS_KEY','')
PAUSE={'q':.55,'s':.45,'a':.12,'o':.6}
app=FastAPI()
app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_methods=['*'],allow_headers=['*'],expose_headers=['X-Hash','X-Dur','X-Parts','X-Lang'])
os.makedirs('/tmp/seg',exist_ok=True)
lock=threading.Semaphore(1)
_T={}
def get_tts(lang='ka'):
    if lang not in _T:
        import sherpa_onnx
        if lang=='ka':v=sherpa_onnx.OfflineTtsVitsModelConfig(model=M+'/ka_GE-natia-medium.onnx',tokens=M+'/tokens.txt',data_dir=M+'/espeak-ng-data',noise_scale=0.45,noise_scale_w=0.55,length_scale=1.12)
        else:v=sherpa_onnx.OfflineTtsVitsModelConfig(model=MF+'/fr_FR-siwis-medium.onnx',tokens=MF+'/tokens.txt',data_dir=MF+'/espeak-ng-data')
        _T[lang]=sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(vits=v,num_threads=1)))
    return _T[lang]
SEG={}
def seg(lang,text):
    h=lang+hid(text)
    if h not in SEG:
        with lock:
            a=get_tts(lang).generate(text,sid=0,speed=1.0)
        if not len(a.samples):raise RuntimeError('tts failed')
        SEG[h]=(a.sample_rate,(np.clip(np.array(a.samples,dtype=np.float32),-1,1)*32767).astype(np.int16))
        if len(SEG)>400:SEG.pop(next(iter(SEG)))
    return SEG[h]
@app.on_event('startup')
def warm():
    threading.Thread(target=get_tts,args=('ka',),daemon=True).start()
@app.get('/health')
def health():return {'ok':True}
@app.post('/tts')
async def tts(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    b=await req.json();q=b.get('q') or {}
    q.setdefault('g',[])
    for g in q['g']:g.setdefault('o',[])
    lang='fr' if b.get('lang')=='fr' else 'ka'
    M_=FR if lang=='fr' else KA
    ps=M_.parts_of(q);fin=M_.fin
    if not ps:raise HTTPException(400,'no text')
    if len(ps)>40:raise HTTPException(400,'too long')
    ch=[];SR=22050
    for kk,t in ps:
        SR,a=seg(lang,fin(t));ch+=[a,np.zeros(int(SR*PAUSE[kk]),dtype=np.int16)]
    arr=np.concatenate(ch[:-1]).astype(np.float32);arr=(arr*(0.92*32767/(np.abs(arr).max() or 1))).astype(np.int16)
    arr=np.concatenate([np.zeros(int(SR*.15),dtype=np.int16),arr])
    with tempfile.NamedTemporaryFile(suffix='.m4a',delete=False) as tf:out=tf.name
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','s16le','-ar',str(SR),'-ac','1','-i','pipe:0','-c:a','aac','-b:a','48k' if lang=='ka' else '32k','-ar','22050','-movflags','+faststart',out],input=arr.tobytes(),check=True)
    data=open(out,'rb').read();os.unlink(out)
    h=hashlib.sha1('|'.join(fin(t) for _,t in ps).encode()).hexdigest()[:12]
    return Response(data,media_type='audio/mp4',headers={'X-Hash':h,'X-Dur':'%.1f'%(len(arr)/SR),'X-Parts':str(len(ps)),'X-Lang':lang})
