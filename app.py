import os,subprocess,tempfile,hashlib,threading,json,asyncio,urllib.request,urllib.error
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

GKEY=os.environ.get('GEMINI_KEY','')
GMODELS=[m for m in [os.environ.get('GEMINI_MODEL'),'gemini-flash-lite-latest','gemini-flash-latest','gemini-3.7-flash','gemini-3.5-flash'] if m]
PROMPT=("""You translate French driving theory exam (code de la route) texts into Georgian, in the style of the official Georgian driving licence tests.
The input is a JSON array of objects {"k":"q"|"a","t":"French text"}. "q" = a question or sub-question, "a" = an answer option. Items appear in exam order, so an answer belongs to the question before it; keep answers of one question grammatically parallel.
Rules:
1. Hybrid style: keep the French exam structure and first person (e.g. ვმოძრაობ, ვუთმობ, ვრთავ, სიჩქარეს ვამცირებ) and short answers, but use the exact terms of the Georgian law on road traffic. Write fluent natural Georgian that keeps the exact meaning of the French; do not add or drop ideas.
2. Lights: feux de position = საგაბარიტო სინათლეები; feux de croisement = ახლო განათების ფარები; feux de route = შორი განათების ფარები; feux diurnes = დღის სავალი სინათლეები; feux de brouillard avant = წინა ნისლსაწინააღმდეგო ფარები; feu(x) de brouillard arrière = უკანა ნისლსაწინააღმდეგო ფარანი; feux de détresse = საავარიო შუქსიგნალიზაცია; clignotants = მოხვევის მაჩვენებლები; feux de stop = სდექ-სიგნალები; feu de recul = უკუსვლის ფარანი.
3. Pedals: use სატერფული, never პედალი: აქსელერატორის სატერფული, მუხრუჭის სატერფული, გადაბმულობის სატერფული.
4. Other required terms: მოძრაობის ზოლი (not რიგი); სატრანსპორტო საშუალება; უკანა ხედვის გარე სარკეები; საგზაო-სატრანსპორტო შემთხვევა; დგომა (not პარკირება); გზის სავალი ნაწილის ფარგლებს გარეთ; შლაგბაუმიანი / უშლაგბაუმო; შემიძლია ვიმოძრაო არაუმეტეს; გავლის უპირატესობა მაქვს; მარჯვენა მოძრაობის ზოლში გადავდივარ (se rabattre).
5. Format: every "q" item ends with a colon (:). Every "a" item starts independently, without the conjunctions ან or რომ, and has one consistent grammatical case and tense with the other answers of its question. Answers like OUI/NON become დიახ/არა.
Return ONLY a JSON array of Georgian strings, same length and same order as the input.
INPUT:
""")
def gcall(items):
    err='';errs=[];body=json.dumps({'contents':[{'parts':[{'text':PROMPT+json.dumps(items,ensure_ascii=False)}]}],'generationConfig':{'responseMimeType':'application/json','temperature':0.2}}).encode()
    for m in GMODELS:
        rq=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'%m,data=body,headers={'Content-Type':'application/json','x-goog-api-key':GKEY})
        try:
            r=json.loads(urllib.request.urlopen(rq,timeout=25).read())
            tx=r['candidates'][0]['content']['parts'][0]['text'];out=json.loads(tx)
            if isinstance(out,list) and len(out)==len(items):return [str(x) for x in out]
            err='bad shape'
        except urllib.error.HTTPError as e:
            err='%s %s'%(e.code,e.read()[:160].decode('utf8','ignore'));errs.append(m+': '+err)
            if e.code in (429,401,403):break
        except Exception as e:err=str(e)[:200];errs.append(m+': '+err)
    raise HTTPException(502,'gemini: '+' | '.join(errs or [err])[:500])
@app.post('/translate')
async def translate(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    if not GKEY:raise HTTPException(503,'GEMINI_KEY not set')
    b=await req.json();it=b.get('items')
    if not isinstance(it,list) or not it or len(it)>60:raise HTTPException(400,'bad items')
    it=[{'k':('q' if isinstance(x,dict) and x.get('k')=='q' else 'a'),'t':(x.get('t') if isinstance(x,dict) else x)} for x in it]
    if any((not isinstance(x['t'],str)) or len(x['t'])>800 for x in it):raise HTTPException(400,'bad items')
    return {'items':await asyncio.to_thread(gcall,it)}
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
