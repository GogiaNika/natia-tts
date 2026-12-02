import os,subprocess,tempfile,hashlib,threading,json
import numpy as np
from scipy.io import wavfile
from fastapi import FastAPI,Request,HTTPException
from fastapi.responses import Response,JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from synth_ka import fin,hid,parts_of
S='/opt/sherpa';M='/opt/natia'
KEY=os.environ.get('TTS_KEY','')
PAUSE={'q':.55,'s':.45,'a':.12,'o':.6}
app=FastAPI()
app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_methods=['*'],allow_headers=['*'],expose_headers=['X-Hash','X-Dur','X-Parts'])
os.makedirs('/tmp/seg',exist_ok=True)
lock=threading.Semaphore(1)
def seg(text):
    h=hid(text);f=f'/tmp/seg/{h}.wav'
    if not os.path.exists(f) or os.path.getsize(f)<200:
        with lock:
            r=subprocess.run([S+'/bin/sherpa-onnx-offline-tts',f'--vits-model={M}/ka_GE-natia-medium.onnx',f'--vits-tokens={M}/tokens.txt',f'--vits-data-dir={M}/espeak-ng-data','--num-threads=1','--vits-noise-scale=0.45','--vits-noise-scale-w=0.55','--vits-length-scale=1.12',f'--output-filename={f}','--sid=0',text],env=dict(os.environ,LD_LIBRARY_PATH=S+'/lib'),capture_output=True)
        if r.returncode or not os.path.exists(f):raise RuntimeError('tts failed')
    sr,a=wavfile.read(f)
    if a.dtype!=np.int16:a=(np.clip(a,-1,1)*32767).astype(np.int16)
    return sr,a
@app.get('/health')
def health():return {'ok':True}
@app.post('/tts')
async def tts(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    b=await req.json();q=b.get('q') or {}
    q.setdefault('g',[])
    for g in q['g']:g.setdefault('o',[])
    ps=parts_of(q)
    if not ps:raise HTTPException(400,'no georgian text')
    if len(ps)>40:raise HTTPException(400,'too long')
    ch=[];SR=22050
    for kk,t in ps:
        SR,a=seg(fin(t));ch+=[a,np.zeros(int(SR*PAUSE[kk]),dtype=np.int16)]
    arr=np.concatenate(ch[:-1]).astype(np.float32);arr=(arr*(0.92*32767/(np.abs(arr).max() or 1))).astype(np.int16)
    arr=np.concatenate([np.zeros(int(SR*.15),dtype=np.int16),arr])
    with tempfile.NamedTemporaryFile(suffix='.m4a',delete=False) as tf:out=tf.name
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','s16le','-ar',str(SR),'-ac','1','-i','pipe:0','-c:a','aac','-b:a','48k','-ar','22050','-movflags','+faststart',out],input=arr.tobytes(),check=True)
    data=open(out,'rb').read();os.unlink(out)
    h=hashlib.sha1('|'.join(fin(t) for _,t in ps).encode()).hexdigest()[:12]
    return Response(data,media_type='audio/mp4',headers={'X-Hash':h,'X-Dur':'%.1f'%(len(arr)/SR),'X-Parts':str(len(ps))})
