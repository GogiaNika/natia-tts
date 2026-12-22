import io,os,re,wave,threading
import numpy as np
from fastapi import FastAPI,Request,HTTPException
from fastapi.responses import Response
from kokoro_onnx import Kokoro

KEY=os.environ.get('KOKORO_KEY','')
app=FastAPI()
_k=[None];_lock=threading.Lock()
def kok():
    if _k[0] is None:_k[0]=Kokoro('/opt/kokoro/kokoro.onnx','/opt/kokoro/voices.bin')
    return _k[0]

@app.get('/')
def root():return {'ok':True,'svc':'kokoro-fr'}

@app.post('/speak')
async def speak(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    b=await req.json();text=str(b.get('text') or '').strip()[:500]
    if not text:raise HTTPException(400,'no text')
    ans=bool(re.match(r'^Réponse\b',text))  # answers are read slower (owner choice)
    sp=float(b.get('speed') or 1.0)*(0.85 if ans else 0.95)
    if ans and not text.endswith('.'):text+='.'
    with _lock:
        s,sr=kok().create(text,voice='ff_siwis',speed=sp,lang='fr-fr')
    pc=(np.clip(np.array(s,dtype=np.float32),-1,1)*32767).astype(np.int16)
    bio=io.BytesIO()
    with wave.open(bio,'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(sr);w.writeframes(pc.tobytes())
    return Response(bio.getvalue(),media_type='audio/wav')
