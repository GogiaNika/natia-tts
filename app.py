import time,io,wave,os,re,subprocess,tempfile,hashlib,threading,json,asyncio,urllib.request,urllib.error,urllib.parse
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
app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_methods=['*'],allow_headers=['*'],expose_headers=['X-Hash','X-Dur','X-Parts','X-Lang','X-Gk','X-Gm','X-Warn'])
os.makedirs('/tmp/seg',exist_ok=True)
lock=threading.Semaphore(1)
_T={}
NZ=[None]
def get_tts(lang='ka'):
    _nz=NZ[0] if lang=='ka' else None
    _key=lang+(str(_nz) if _nz else '')
    if _key not in _T:
        import sherpa_onnx
        if lang=='ka':v=sherpa_onnx.OfflineTtsVitsModelConfig(model=M+'/ka_GE-natia-medium.onnx',tokens=M+'/tokens.txt',data_dir=M+'/espeak-ng-data',noise_scale=(_nz[0] if _nz else float(os.environ.get('KA_NS','0.2'))),noise_scale_w=(_nz[1] if _nz else float(os.environ.get('KA_NW','0.3'))),length_scale=float(os.environ.get('KA_LEN','1.2')))
        else:v=sherpa_onnx.OfflineTtsVitsModelConfig(model=MF+'/fr_FR-siwis-medium.onnx',tokens=MF+'/tokens.txt',data_dir=MF+'/espeak-ng-data')
        _T[_key]=sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(vits=v,num_threads=1)))
    return _T[_key]
SEG={}
CP=float(os.environ.get('KA_CP','0.22'))
def split_ph(t,coarse=False):
    if coarse:
        _c=[p.strip() for p in re.split(r'(?<=[.?!])\s+',t) if p.strip()]
        return _c or [t]
    # split a Georgian sentence into short phrases (after , ; :) so the voice never rushes through a long one and skips letters
    ps=[p.strip() for p in re.split(r'(?<=[,;:.?!])\s+',t) if p.strip()]
    out=[]
    for p in ps:
        _nw=len(re.findall(r'[ა-ჰ]+',p))
        if out and (True if re.fullmatch(r'პასუხი [ა-ჰ]+,',out[-1]) else _nw<3):out[-1]+=' '+p   # never glue an answer text onto its "პასუხი X," label (different intonation otherwise)
        else:out.append(p)
    if len(out)>1 and len(re.findall(r'[ა-ჰ]+',out[0]))<2:out[1]=out[0]+' '+out[1];out=out[1:]
    return out or [t]
RATE=float(os.environ.get('KA_RATE','6.2'))   # target Georgian speech rate: vowels per second of voiced audio (0 = off)
BAND=float(os.environ.get('KA_BAND','0.08'))  # leave phrases alone if within +-8% of the target
NUMK=float(os.environ.get('KA_NUM','0.90'))  # phrases that contain numbers are read this much slower (0.90 = 10% slower, 1 = no change)
def fit_rate(lang,text,arr,sr,k=1.0):
    # 1) even out speaking speed toward RATE (vowels/second); 2) if the phrase contains numbers (k<1) slow it down by the factor k
    try:
        if lang!='ka' or RATE<=0:return arr
        nv=len(re.findall(r'[აეიოუ]',text))
        if nv<4:return arr
        idx=np.where(np.abs(arr)>700)[0]
        if len(idx)<sr*0.3:return arr
        dur=(idx[-1]-idx[0])/sr
        f=1.0
        if abs((nv/dur)/RATE-1)>BAND:f=min(1.2,max(0.85,RATE/(nv/dur)))
        f=min(1.2,max(0.75,f*k))
        if abs(f-1)<0.01:return arr
        r=subprocess.run(['ffmpeg','-y','-loglevel','error','-f','s16le','-ar',str(sr),'-ac','1','-i','pipe:0','-filter:a','atempo=%.4f'%f,'-f','s16le','-ar',str(sr),'-ac','1','pipe:1'],input=arr.tobytes(),capture_output=True,check=True)
        out=np.frombuffer(r.stdout,dtype=np.int16)
        return out if len(out)>sr*0.2 else arr
    except Exception:return arr
def seg(lang,text,num=False,legacy=False):
    h=lang+hid(text)+('n' if num else '')+(('L%s'%legacy) if legacy else '')+(str(NZ[0]) if (NZ[0] and lang=='ka') else '')
    if lang=='fr' and not legacy and os.environ.get('FR_SPACE_URL') and os.environ.get('FR_SPACE_KEY'):
        hh='S'+h
        if hh in SEG:return SEG[hh]
        try:
            _rq=urllib.request.Request(os.environ['FR_SPACE_URL'].rstrip('/')+'/speak',data=json.dumps({'text':text,'speed':1.0}).encode(),headers={'Content-Type':'application/json','x-key':os.environ['FR_SPACE_KEY']})
            _w=urllib.request.urlopen(_rq,timeout=float(os.environ.get('FR_SPACE_TIMEOUT','90'))).read()
            with wave.open(io.BytesIO(_w)) as _wf:
                _sr=_wf.getframerate();_pc=np.frombuffer(_wf.readframes(_wf.getnframes()),dtype=np.int16).copy()
            if len(_pc):
                SEG[hh]=(_sr,_pc)
                if len(SEG)>400:SEG.pop(next(iter(SEG)))
                return SEG[hh]
        except Exception as _e:
            print('FR space failed, fallback to local:',str(_e)[:120],flush=True)
    if h not in SEG:
        with lock:
            a=get_tts(lang).generate(text,sid=0,speed=1.0)
        if not len(a.samples):raise RuntimeError('tts failed')
        _pc=(np.clip(np.array(a.samples,dtype=np.float32),-1,1)*32767).astype(np.int16)
        SEG[h]=(a.sample_rate,_pc if legacy else fit_rate(lang,text,_pc,a.sample_rate,NUMK if num else 1.0))
        if len(SEG)>400:SEG.pop(next(iter(SEG)))
    return SEG[h]
@app.on_event('startup')
def warm():
    threading.Thread(target=get_tts,args=('ka',),daemon=True).start()
@app.get('/health')
def health():
    try:
        import pyworld;w=True
    except Exception as e:w=str(e)[:80]
    try:
        import falls;so=falls.selftest()
    except Exception as e:so=str(e)[:80]
    return {'ok':True,'v':'clean-48','fall':w,'soft':so}

GKEY=os.environ.get('GEMINI_KEY','')
GMODELS=[m for m in [os.environ.get('GEMINI_MODEL'),'gemini-flash-latest','gemini-flash-lite-latest','gemini-3.7-flash','gemini-3.5-flash'] if m]
PROMPT=("""You translate French driving theory exam (code de la route) texts into Georgian, in the style of the official Georgian driving licence tests.
The input is a JSON array of objects {"k":"q"|"a","t":"French text"}. "q" = a question or sub-question, "a" = an answer option. Items appear in exam order, so an answer belongs to the question before it; keep answers of one question grammatically parallel.
CRITICAL: translate every item strictly on its own. An answer must contain ONLY the information of its own French text: never copy, merge or borrow ideas, words or conditions from the question or from the other answers (answers are alternatives, often wrong ones, and must stay different from each other). Use neighbouring items only to keep the grammar parallel and the sentence flowing from the question. Do not make an answer longer or more detailed than its French text.
MOST IMPORTANT: NEVER translate word by word. First understand the meaning of the whole French sentence, then re-write it as a native Georgian author of a driving licence test would write it from scratch: natural word order, natural Georgian verbs and collocations, no French syntax, no calques, no stiff or bookish phrasing. Restructure the sentence freely (change word order, turn nouns into verbs and the reverse, merge or split clauses) as long as the exact meaning, every condition and every number stay the same. Each question together with each of its answers must read as one smooth, grammatical Georgian sentence (the answer completes the question). If a literal rendering sounds foreign to a Georgian ear, rephrase it.
Rules:
1. Hybrid style: keep the French exam structure and first person (e.g. ვმოძრაობ, ვუთმობ, ვრთავ, სიჩქარეს ვამცირებ) and short answers, but use the exact terms of the Georgian law on road traffic. Write fluent natural Georgian that keeps the exact meaning of the French; do not add or drop ideas.
2. Lights: feux de position = საგაბარიტო სინათლეები; feux de croisement = ახლო განათების ფარები; feux de route = შორი განათების ფარები; feux diurnes = დღის სავალი სინათლეები; feux de brouillard avant = წინა ნისლსაწინააღმდეგო ფარები; feu(x) de brouillard arrière = უკანა ნისლსაწინააღმდეგო ფარანი; feux de détresse = საავარიო შუქსიგნალიზაცია; clignotants = მოხვევის მაჩვენებლები; feux de stop = სდექ-სიგნალები; feu de recul = უკუსვლის ფარანი.
3. Pedals: use სატერფული, never პედალი: აქსელერატორის სატერფული, მუხრუჭის სატერფული, გადაბმულობის სატერფული.
4. Other required terms: მოძრაობის ზოლი (not რიგი); სატრანსპორტო საშუალება; უკანა ხედვის გარე სარკეები; საგზაო-სატრანსპორტო შემთხვევა; დგომა (not პარკირება); გზის სავალი ნაწილის ფარგლებს გარეთ; შლაგბაუმიანი / უშლაგბაუმო; შემიძლია ვიმოძრაო არაუმეტეს; გავლის უპირატესობა მაქვს; მარჯვენა მოძრაობის ზოლში გადავდივარ (se rabattre).
5. Format: every "q" item ends with a colon (:). Every "a" item starts independently, without the conjunctions ან or რომ, and has one consistent grammatical case and tense with the other answers of its question. Answers like OUI/NON become დიახ/არა.
Examples of the exact style wanted (written by the author, imitate them):\nQ: Je dois habiter dans cette ville pour pouvoir utiliser un vélo: => ველოსიპედის გამოსაყენებლად ამ ქალაქის მცხოვრები უნდა ვიყო:\nQ: En réduisant mon utilisation de la voiture en ville: => ქალაქში ავტომობილით გადაადგილების სიხშირის შემცირებით:\nQ: Pour les déplacements urbains de courte distance, je privilégie: => ქალაქში მოკლე მანძილზე გადაადგილებისთვის უპირატესობას ვანიჭებ:\nQ: Je profite de cette borne pour attacher mon vélo personnel: => ჩემს პირად ველოსიპედს ამ სპეციალურ სადგამზე ვამაგრებ:\nQ: Je peux perdre des points en commettant une infraction: => საგზაო წესების დარღვევისთვის მართვის მოწმობის ქულები შეიძლება დამაკლდეს:\nQ: Pour pratiquer l’écoconduite, je passe les vitesses au même régime moteur: => ეკონომიური და ეკოლოგიური მართვისთვის გადაცემებს ძრავის ბრუნვის ერთსა და იმავე მაჩვენებელზე ვრთავ:\nQ: Adopter une conduite souple en anticipant: => წინასწარ გათვლილი, მშვიდი და თანაბარი მართვა:\nQ: Anticiper et décélérer en avance permet de: => გზაზე არსებული ვითარების წინასწარ გათვალისწინება და სიჩქარის დროულად შენელება ხელს უწყობს:\nQ: L’utilisation du « Stop and Start » me permet: => „Stop and Start“ სისტემის მეშვეობით შესაძლებელია:\nA: je réduis la pollution sonore => ვამცირებ ხმაურის დონეს\nA: je réduis la pollution atmosphérique => ვამცირებ ჰაერის დაბინძურებას\nA: je préserve la qualité de vie des résidents => ხელს ვუწყობ ქალაქის მოსახლეობის ცხოვრების ხარისხის შენარჩუნებას\nA: je supprime tout risque d’accident => სრულად აღმოვფხვრი ავტოსაგზაო შემთხვევების რისკს\nA: me permet d’économiser du carburant => საწვავის ხარჯის შემცირების საშუალებას მაძლევს\nA: protège mes plaquettes et disques de frein => სამუხრუჭე ხუნდებსა და დისკებს ცვეთისგან იცავს\nA: limiter la consommation de carburant pour un véhicule essence => ბენზინზე მომუშავე ავტომობილის საწვავის ხარჯის შემცირებას\nA: favoriser la recharge de la batterie pour un véhicule électrique => ელექტრომობილის ბატარეის დამუხტვის პროცესის ხელშეწყობას\nA GOOD FULL EXAMPLE (one question with its four answers, this is exactly the target quality and style):\nQ: Pour emprunter la prochaine sortie: => მომდევნო გასასვლელით რომ გავიდე:\nA: je reste sur cette voie => ამ ზოლში ვრჩები\nA: je me rabats à droite dès que possible => როგორც კი შესაძლებლობა მომეცემა, მარჯვნივ გადავდივარ\nA: je ralentis => სიჩქარეს ვამცირებ\nA: j'accélère => სიჩქარეს ვუმატებ\nAnother example (measurements, put the number first, no literal "gram" constructions):\nQ: Le champ visuel est d’environ: => მხედველობის არე დაახლოებით შეადგენს:\nA: 180° à l’arrêt => გაჩერებულ მდგომარეობაში 180°-ს\nAnother example (answers stay separate, each only its own meaning):\nQ: Après une suspension de permis pour alcool, je peux le récupérer: => ალკოჰოლის გამო მართვის მოწმობის შეჩერების შემდეგ მართვის უფლების აღდგენა შემიძლია:\nA: une fois le temps de la suspension écoulé => შეჩერების ვადის გასვლის შემდეგ\nA: avec un avis favorable de la commission médicale de mon département => ჩემი რეგიონის სამედიცინო კომისიის დადებითი დასკვნით\nNotice: the purpose "Pour + infinitive" becomes a natural Georgian clause ("... რომ გავიდე:"), not a literal "..-სთვის"; the answers are short first-person present-tense sentences; no word-for-word copying of French structure.\nTERMINOLOGY: use the official terminology of the Georgian Law on Road Traffic (საქართველოს კანონი „საგზაო მოძრაობის შესახებ“), the Georgian traffic rules and the wording of the official Georgian driving licence (მართვის მოწმობა) theory tests wherever such a term exists (signs, markings, right of way, overtaking, stopping/standing, lanes, vehicle categories, speed limits, penalties, documents, etc.). Prefer the established official term over any invented or literal one.
WORKFLOW (mandatory): for every item write a first draft "d", then critically re-read it against the French original and the terminology above: is the meaning exactly the same, is every term the official one, does it sound like a native test author, do question and answers fit together? If anything is weak, unnatural, literal or uses a non-official term, fix it. Put the final, best, complete version in "f". If the French is unclear or ambiguous, choose the most likely meaning in a traffic-law context and still give the best complete Georgian version.
Give THREE distinct final variants per item in "v": v[0] = closest to the official Georgian test wording and terminology; v[1] = the most natural, fluent everyday-clear phrasing; v[2] = a shorter, simpler wording that is still complete. All three must keep the exact meaning and follow the format rules; they must differ in wording, not in meaning. Put the one you consider best first.
Return ONLY a JSON array of objects {"d":"draft","v":["variant 1","variant 2","variant 3"]}, same length and same order as the input.
INPUT:
""")
def gcall(items):
    err='';errs=[];body=json.dumps({'contents':[{'parts':[{'text':PROMPT+json.dumps(items,ensure_ascii=False)}]}],'generationConfig':{'responseMimeType':'application/json','temperature':0.5}}).encode()
    import time
    for m in GMODELS+GMODELS[:2]:
        rq=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'%m,data=body,headers={'Content-Type':'application/json','x-goog-api-key':GKEY})
        try:
            r=json.loads(urllib.request.urlopen(rq,timeout=55).read())
            tx=r['candidates'][0]['content']['parts'][0]['text'];out=json.loads(tx)
            if isinstance(out,list) and len(out)==len(items):return [[str(y) for y in (x.get('v') if isinstance(x,dict) and isinstance(x.get('v'),list) and x.get('v') else [(x.get('f') or x.get('d') or '') if isinstance(x,dict) else x])][:3] for x in out]
            err='bad shape'
        except urllib.error.HTTPError as e:
            err='%s %s'%(e.code,e.read()[:160].decode('utf8','ignore'));errs.append(m+': '+err)
            if e.code in (401,403):break
            if e.code in (429,503):time.sleep(3)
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
    V=await asyncio.to_thread(gcall,it);return {'items':[v[0] for v in V],'alts':V}
FIXP=("""You are a Georgian proofreader for Georgian driving theory exam texts (code de la route). For every input string: (1) fix spelling mistakes, typos, missing or doubled letters (for example ვაქტიურებ -> ვააქტიურებ) and obvious grammar slips, keeping the meaning, wording and style exactly; do NOT paraphrase or translate; keep French words, numbers, punctuation and a trailing colon as they are; if the text is already correct return it unchanged. Return ONLY a JSON array of strings, same length and order as the input.
INPUT:
""")
def gfix(items):
    import time
    body=json.dumps({'contents':[{'parts':[{'text':FIXP+json.dumps(items,ensure_ascii=False)}]}],'generationConfig':{'responseMimeType':'application/json','temperature':0}}).encode()
    errs=[]
    for m in GMODELS+GMODELS[:1]:
        rq=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'%m,data=body,headers={'Content-Type':'application/json','x-goog-api-key':GKEY})
        try:
            r=json.loads(urllib.request.urlopen(rq,timeout=55).read())
            out=json.loads(r['candidates'][0]['content']['parts'][0]['text'])
            if isinstance(out,list) and len(out)==len(items) and all(isinstance(x,str) for x in out):return out
            errs.append(m+': bad shape')
        except urllib.error.HTTPError as e:
            errs.append('%s: %s'%(m,e.code))
            if e.code in (401,403):break
            if e.code in (429,503):time.sleep(3)
        except Exception as e:errs.append(m+': '+str(e)[:120])
    raise HTTPException(502,'gemini: '+' | '.join(errs)[:400])
@app.post('/fixka')
async def fixka(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    if not GKEY:raise HTTPException(503,'GEMINI_KEY not set')
    b=await req.json();it=b.get('items')
    if not isinstance(it,list) or not it or len(it)>60 or any((not isinstance(x,str)) or len(x)>800 for x in it):raise HTTPException(400,'bad items')
    return {'items':await asyncio.to_thread(gfix,it)}
# word order for the voice (owner request 2026-12-30): Gemini often swallows the last syllable of a sentence that ends in -ებს/-ობს. Only the ORDER of the words may change.
REOP="""Input: JSON array of {"ka":"Georgian sentence from a driving theory exam","fr":"French original","ans":["answers that follow this question, may be empty"]}.
The Georgian sentence ends with a word in -ბს (ამცირებს, ფარებს, მოქმედებს...). Give the same sentence with the words in another order, so that its LAST word does not end in -ბს.
Rules: use exactly the same words, each once, unchanged letter for letter, nothing added or dropped; only the order changes. The result must be natural, fluent Georgian that a teacher would really say, with the same meaning; keep an adjective next to its noun and a negation (არ, ვერ, არასდროს) directly before its verb. It must be a plain statement, never sound like a question. Keep the final colon if there is one.
Return an empty string when this is impossible or would sound strange, and also when the sentence is completed by its answers (the answers continue the last word, e.g. "ეს ნიშანი მიუთითებს:" + "სკოლაზე").
Return ONLY a JSON array of strings, same length and order as the input."""
def _wset(t):return sorted(re.findall(r'[^\W_]+',str(t)))
def reord(items):
    body=json.dumps({'contents':[{'parts':[{'text':REOP+'\nINPUT:\n'+json.dumps(items,ensure_ascii=False)}]}],'generationConfig':{'responseMimeType':'application/json','temperature':0.2}}).encode();errs=[]
    for m in ('gemini-3.8-flash','gemini-flash-latest','gemini-flash-lite-latest'):
        rq=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'%m,data=body,headers={'Content-Type':'application/json','x-goog-api-key':GKEY})
        try:
            out=json.loads(json.loads(urllib.request.urlopen(rq,timeout=40).read())['candidates'][0]['content']['parts'][0]['text'])
            if isinstance(out,list) and len(out)==len(items):
                r=[]
                for x,it in zip(out,items):
                    x=re.sub(r'\s+',' ',str(x or '')).strip();ok=bool(x) and x!=it['ka'].strip() and _wset(x)==_wset(it['ka']) and not re.search(r'ბს\W*$',x) and '?' not in x
                    if ok:x=x.rstrip(' .:')+(':' if it['ka'].rstrip().endswith(':') else '')
                    r.append(x if ok else '')
                return r
            errs.append(m+': bad shape')
        except urllib.error.HTTPError as e:errs.append('%s: %s'%(m,e.code))
        except Exception as e:errs.append(m+': '+str(e)[:80])
    raise HTTPException(502,'gemini: '+' | '.join(errs)[:300])
@app.post('/reord')
async def reord_(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    if not GKEY:raise HTTPException(503,'GEMINI_KEY not set')
    b=await req.json();it=b.get('items')
    if not isinstance(it,list) or not it or len(it)>40 or any(not isinstance(x,dict) or not isinstance(x.get('ka'),str) or len(x['ka'])>500 for x in it):raise HTTPException(400,'bad items')
    it=[{'ka':x['ka'],'fr':str(x.get('fr') or '')[:500],'ans':[str(y)[:160] for y in (x.get('ans') or [])[:5]]} for x in it]
    return {'items':await asyncio.to_thread(reord,it)}
# whole question reworded so that nothing ends in -ბს (owner request 2026-12-30, model: his 27·34 "უპირატესობას ვანიჭებ: ... საბურავებს" -> "მირჩევნია გამოვიყენო: ... საბურავები")
ALTP="""You are a native Georgian author of a driving licence test and a French-Georgian translator. Input: one exam question as JSON: {"fr":French question,"ka":current Georgian,"g":[{"sub_fr","sub_ka","ans":[{"fr","ka"}]}]}. "sub" is an optional sub-question. Each answer continues the (sub-)question before it.
A voice engine swallows the last syllable of phrases that END in a word in -ბს (ფარებს, საბურავებს, ამცირებს, მიუთითებს). Write 3 different versions of the whole question in Georgian in which NO question, sub-question or answer ends in a word in -ბს.
Ways to do it: change the verb of the question so that the answers become nominative (ვიყენებ: ფარებს -> შემიძლია გამოვიყენო: ფარები; უპირატესობას ვანიჭებ: საბურავებს -> მირჩევნია გამოვიყენო: საბურავები); use another verb (ამცირებს -> იწვევს ... შემცირებას; მიუთითებს -> ნიშნავს); use the singular when the meaning allows it; use a synonym (ფარებს -> განათებას); or move the word away from the end.
Rules: keep the exact meaning of the French, its modality (can / must / do), negations, numbers and units; never make an answer more or less correct than in French; every answer must fit the question grammatically (cases!); natural, simple, spoken but correct Georgian, first person where the original has it; keep parts that are already fine unchanged; questions and sub-questions end with a colon, answers have no final mark; never a question mark; OUI = დიახ and NON = არა stay. Terms: ავტომობილი (not მანქანა), საგზაო ნიშანი, უსაფრთხოების დისტანცია, სავალი ნაწილი, მოხვევის მაჩვენებელი, საგაბარიტო სინათლეები.
Return ONLY JSON: {"v":[{"ka":"...","g":[{"sub":"" ,"ans":["..."]}]}]} with the same number of groups and answers in the same order; "sub" is "" when the input has none. Best version first."""
_EB=re.compile(r'ბს[^ა-ჰ]*$')
def alt(q):
    G=q['g'];inp={'fr':q['fr'],'ka':q['ka'],'g':[{'sub_fr':g['sub'][0],'sub_ka':g['sub'][1],'ans':[{'fr':o[0],'ka':o[1]} for o in g['o']]} for g in G]};num=lambda t:re.findall(r'\d+(?:[.,]\d+)?',t);cl=lambda t,c:(re.sub(r'\s+',' ',str(t or '')).strip().rstrip(' .:;')+(':' if c else ''))
    old=[q['ka']]+[x for g in G for x in [g['sub'][1]]+[o[1] for o in g['o']] if x];nb=sum(bool(_EB.search(x)) for x in old)
    body=json.dumps({'contents':[{'parts':[{'text':ALTP+'\nINPUT:\n'+json.dumps(inp,ensure_ascii=False)}]}],'generationConfig':{'responseMimeType':'application/json','temperature':0.6}}).encode();errs=[]
    for m in ('gemini-3.8-flash','gemini-3.1-pro-preview','gemini-flash-latest'):
        rq=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'%m,data=body,headers={'Content-Type':'application/json','x-goog-api-key':GKEY})
        try:
            V=json.loads(json.loads(urllib.request.urlopen(rq,timeout=60).read())['candidates'][0]['content']['parts'][0]['text'])['v'];R=[];seen=set()
            for v in V:
                try:
                    if len(v['g'])!=len(G) or any(len(a['ans'])!=len(g['o']) for a,g in zip(v['g'],G)):continue
                    r={'ka':cl(v['ka'],q['ka'].rstrip().endswith(':')) if q['ka'].strip() else '','g':[{'sub':cl(a.get('sub'),g['sub'][1].rstrip().endswith(':')) if g['sub'][1].strip() else '','o':[cl(x,0) if o[1].strip() not in ('დიახ','არა') else o[1] for x,o in zip(a['ans'],g['o'])]} for a,g in zip(v['g'],G)]}
                    new=[r['ka']]+[x for a in r['g'] for x in [a['sub']]+a['o'] if x];z=json.dumps(r,ensure_ascii=False)
                    if len(new)!=len(old) or any(num(x)!=num(y) for x,y in zip(old,new)) or '?' in z or z in seen or new==old:continue
                    seen.add(z);r['left']=sum(bool(_EB.search(x)) for x in new)
                    if r['left']<nb or (nb==0 and r['left']==0):R.append(r)
                except Exception:continue
            if R:return sorted(R,key=lambda r:r['left'])[:3]
            errs.append(m+': nothing usable')
        except urllib.error.HTTPError as e:errs.append('%s: %s'%(m,e.code))
        except Exception as e:errs.append(m+': '+str(e)[:80])
    if any('nothing usable' in x for x in errs):return []
    raise HTTPException(502,'gemini: '+' | '.join(errs)[:300])
@app.post('/alt')
async def alt_(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    if not GKEY:raise HTTPException(503,'GEMINI_KEY not set')
    b=await req.json();q=b.get('q') or {}
    try:q={'fr':str(q.get('fr') or '')[:800],'ka':str(q.get('ka') or '')[:800],'g':[{'sub':[str(x or '')[:500] for x in ((g.get('sub') or ['',''])+['',''])[:2]],'o':[[str(o[0])[:400],str(o[1])[:400]] for o in g['o']][:8]} for g in q['g']][:6]}
    except Exception:raise HTTPException(400,'bad q')
    return {'v':await asyncio.to_thread(alt,q)}
REFP=("""You edit Georgian translations of French driving theory exam (code de la route) texts. Input: JSON array of {"fr":"French original","ka":"current Georgian","k":"q"|"a"} and MODE.
MODE refine: polish the Georgian so it is natural, simple and clear, keeping the exact meaning, numbers and negation of the French. Prefer lively, everyday spoken Georgian, the way a person would say it aloud, over bookish or bureaucratic wording, short sentences, common words; keep the official terms listed below. MODE short: make the Georgian shorter (fewer words) with the same meaning, numbers and negation.
WORK LIKE A PROFESSIONAL FRENCH-TO-GEORGIAN TRANSLATOR AND EDITOR, NOT A WORD-BY-WORD CORRECTOR: translate the French original afresh as an experienced professional translator would, faithful to meaning and register, idiomatic and fluent, and use the current Georgian only as a draft that you may fully rewrite; first understand the meaning of the whole French sentence and of the question together with its answers (an answer must grammatically and logically complete the question before it, e.g. matching case endings), then rewrite the Georgian sentence from scratch the way a native author of a driving licence test would say it, with natural word order, natural verbs and collocations, no French syntax and no calques. Change as many words as needed, restructure freely, but never change the meaning, numbers or negation. NEVER spell numbers in words and never change a digit: keep every number and unit exactly as digits, e.g. 1,50 მეტრს stays 1,50 მეტრს. Write numbers and units in plain written form (e.g. 1,50 მეტრს, not 1,50 -მეტრს), with no stray spaces or hyphens. Do not copy the current wording if a clearly better natural phrasing exists.
Rules: say ავტომობილი (not მანქანა); საგზაო ნიშანი; მართვის მოწმობა; სკუტერი; საგზაო მონიშვნა for road markings; for abbreviations write the Georgian term followed by („ABBR“) in quotes. k=q ends with a colon ':' ; k=a never ends with a period or colon. If the current Georgian is already good, return it unchanged.
Return ONLY a JSON array of strings, same length and order as the input.
""")
RMODELS=[m for m in dict.fromkeys([os.environ.get('GEMINI_MODEL'),'gemini-3.1-pro-preview','gemini-3.8-flash','gemini-flash-latest','gemini-flash-lite-latest']) if m]
def gref(items,mode):
    import time
    body=json.dumps({'contents':[{'parts':[{'text':REFP+'MODE: '+mode+'\nINPUT:\n'+json.dumps(items,ensure_ascii=False)}]}],'generationConfig':{'responseMimeType':'application/json','temperature':0.2}}).encode()
    errs=[]
    for m in RMODELS:
        rq=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'%m,data=body,headers={'Content-Type':'application/json','x-goog-api-key':GKEY})
        try:
            r=json.loads(urllib.request.urlopen(rq,timeout=55).read())
            out=json.loads(r['candidates'][0]['content']['parts'][0]['text'])
            if isinstance(out,list) and len(out)==len(items) and all(isinstance(x,str) for x in out):return ([x if re.findall(r'\d+(?:[.,]\d+)?',x)==re.findall(r'\d+(?:[.,]\d+)?',it['ka']) else it['ka'] for x,it in zip(out,items)],m,errs)
            errs.append(m+': bad shape')
        except urllib.error.HTTPError as e:
            errs.append('%s: %s'%(m,e.code))
            if e.code in (429,503):time.sleep(3)
        except Exception as e:errs.append(m+': '+str(e)[:120])
    raise HTTPException(502,'gemini: '+' | '.join(errs)[:400])
@app.post('/refine')
async def refine(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    if not GKEY:raise HTTPException(503,'GEMINI_KEY not set')
    b=await req.json();it=b.get('items');mode='short' if b.get('mode')=='short' else 'refine'
    if not isinstance(it,list) or not it or len(it)>30 or any((not isinstance(x,dict)) or len(str(x.get('fr','')))>1500 or len(str(x.get('ka','')))>1500 for x in it):raise HTTPException(400,'bad items')
    it=[{'fr':str(x.get('fr','')),'ka':str(x.get('ka','')),'k':'q' if x.get('k')=='q' else 'a'} for x in it]
    r_,m_,e_=await asyncio.to_thread(gref,it,mode)
    return {'items':r_,'model':m_,'skipped':e_}
NORMP=("""You prepare Georgian driving-exam sentences to be read aloud by a Georgian text-to-speech engine. For every input string return the SAME sentence in a form that is easiest to pronounce correctly: fix spelling mistakes and missing/doubled letters (e.g. ვაქტიურებ -> ვააქტიურებ); write numbers, units, percent signs and abbreviations as spoken Georgian words (e.g. 50 კმ/სთ -> ორმოცდაათი კილომეტრი საათში); add commas where a speaker would naturally pause between clauses; keep every word, the meaning, the order and any French words unchanged; do not add or remove information; keep a trailing colon. Return ONLY a JSON array of strings, same length and order as the input.
INPUT:
""")
_NC={}
def gnorm(texts):
    need=[t for t in dict.fromkeys(texts) if t not in _NC]
    if need and GKEY:
        body=json.dumps({'contents':[{'parts':[{'text':NORMP+json.dumps(need,ensure_ascii=False)}]}],'generationConfig':{'responseMimeType':'application/json','temperature':0}}).encode()
        for m in GMODELS[:2]:
            try:
                rq=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'%m,data=body,headers={'Content-Type':'application/json','x-goog-api-key':GKEY})
                out=json.loads(json.loads(urllib.request.urlopen(rq,timeout=25).read())['candidates'][0]['content']['parts'][0]['text'])
                if isinstance(out,list) and len(out)==len(need) and all(isinstance(x,str) and x.strip() for x in out):
                    for a,b2 in zip(need,out):
                        if 0.6<len(b2)/max(1,len(a))<1.8:_NC[a]=b2.strip()
                    break
            except Exception:pass
    return [_NC.get(t,t) for t in texts]
OCRP="""This is a screenshot or photo of a French driving theory exam (code de la route) question, for example from an app. Extract ONLY the exam text exactly as written, with the original French spelling and accents; ignore buttons, timers, progress bars, ads, explanations and any other interface text. Return JSON: {"q": "the question text (if the question has a heading ending with a colon keep it)", "a": ["answer A text", "answer B text", ...], "ok": [indexes of answers that are visibly marked as correct, or [] if none is marked], "unsure": ["any part you could not read with confidence"]}. Do not include the letters A/B/C/D in the answer texts. Do not translate, do not add or invent anything, do not answer the question yourself. If a part is unreadable, leave it empty and list it in "unsure"."""
def gocr(b64,mime):
    import time
    body=json.dumps({'contents':[{'parts':[{'text':OCRP},{'inline_data':{'mime_type':mime,'data':b64}}]}],'generationConfig':{'responseMimeType':'application/json','temperature':0}}).encode()
    errs=[]
    for m in GMODELS+GMODELS[:1]:
        rq=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'%m,data=body,headers={'Content-Type':'application/json','x-goog-api-key':GKEY})
        try:
            r=json.loads(urllib.request.urlopen(rq,timeout=55).read())
            o=json.loads(r['candidates'][0]['content']['parts'][0]['text'])
            if isinstance(o,list) and o:o=o[0]
            if isinstance(o,dict):
                a=[str(x) for x in (o.get('a') or [])][:4]
                return {'q':str(o.get('q') or ''),'a':a,'ok':[i for i in (o.get('ok') or []) if isinstance(i,int)],'unsure':[str(x) for x in (o.get('unsure') or [])]}
            errs.append(m+': bad shape')
        except urllib.error.HTTPError as e:
            errs.append('%s: %s %s'%(m,e.code,e.read()[:120].decode('utf8','ignore')))
            if e.code in (401,403):break
            if e.code in (429,503):time.sleep(3)
        except Exception as e:errs.append(m+': '+str(e)[:120])
    raise HTTPException(502,'gemini: '+' | '.join(errs)[:500])
@app.post('/ocr')
async def ocr(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    if not GKEY:raise HTTPException(503,'GEMINI_KEY not set')
    b=await req.json();d=b.get('img') or ''
    if not isinstance(d,str) or len(d)<100 or len(d)>6_000_000:raise HTTPException(400,'bad image')
    return await asyncio.to_thread(gocr,d,'image/jpeg')
ASRP="Transcribe this Georgian speech into Georgian script, EXACTLY and literally as it is pronounced. Do NOT correct, normalise or guess: if a word is mispronounced, garbled, cut off or skipped, write what you actually hear (or [?] where unintelligible). Numbers: write them as words. Output only the transcript text, nothing else."
def gasr(b64,mime):
    import time
    def mk(m,think):
        gc={'temperature':0,'maxOutputTokens':2048}
        if think and 'lite' not in m:gc['thinkingConfig']={'thinkingBudget':0}
        return json.dumps({'contents':[{'parts':[{'text':ASRP},{'inline_data':{'mime_type':mime,'data':b64}}]}],'generationConfig':gc}).encode()
    errs=[]
    for rnd in range(3):
        for m in GMODELS:
            rq=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'%m,data=mk(m,True),headers={'Content-Type':'application/json','x-goog-api-key':GKEY})
            try:
                r=json.loads(urllib.request.urlopen(rq,timeout=40).read())
                return {'text':str(r['candidates'][0]['content']['parts'][0]['text']).strip(),'model':m}
            except urllib.error.HTTPError as e:
                errs.append('%s: %s %s'%(m,e.code,e.read()[:100].decode('utf8','ignore')))
                if e.code in (401,403):raise HTTPException(502,'gemini: '+errs[-1][:300])
            except Exception as e:errs.append(m+': '+str(e)[:100])
        time.sleep(3)
    raise HTTPException(502,'gemini: '+' | '.join(errs[-4:])[:500])
@app.post('/asr')
async def asr(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    if not GKEY:raise HTTPException(503,'GEMINI_KEY not set')
    b=await req.json();d=b.get('aud') or '';mime=b.get('mime') or 'audio/mp3'
    if not isinstance(d,str) or len(d)<100 or len(d)>8_000_000:raise HTTPException(400,'bad audio')
    return await asyncio.to_thread(gasr,d,mime)
@app.post('/vedit')
async def vedit_(req:Request):
    """voice editor of the owner: applies his cuts/lowerings to an existing recording, generates nothing"""
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    b=await req.json();d=b.get('aud') or '';ops=b.get('ops') or []
    if not isinstance(d,str) or len(d)<100 or len(d)>8_000_000 or not isinstance(ops,list):raise HTTPException(400,'bad audio')
    try:
        import base64,vedit
        if b.get('quick') in('pk','auto','ask'):
            import auto
            return await asyncio.to_thread(auto.handle,base64.b64decode(d),ops,b['quick'])
        return await asyncio.to_thread(vedit.edit,base64.b64decode(d),ops)
    except (ValueError,KeyError,TypeError) as e:raise HTTPException(400,'vedit: '+str(e)[:120])
def edge_mp3(text,voice,rate):
    import edge_tts
    async def go():
        c=edge_tts.Communicate(text,voice,rate=rate);buf=b''
        async for ch in c.stream():
            if ch['type']=='audio':buf+=ch['data']
        return buf
    return asyncio.run(go())
CKEY=os.environ.get('CARTESIA_KEY','')
CMODEL=os.environ.get('CARTESIA_MODEL','sonic-3')
_CV={}
def c_hdr():return {'Authorization':'Bearer '+CKEY,'Cartesia-Version':'2026-08-14','Content-Type':'application/json','User-Agent':'natia-tts/1'}
def c_voices():
    out=[];url='https://api.cartesia.ai/voices?language=ka&limit=100'
    r=json.loads(urllib.request.urlopen(urllib.request.Request(url,headers=c_hdr()),timeout=30).read())
    for v in (r.get('data') if isinstance(r,dict) else r) or []:out.append({'id':v.get('id'),'name':v.get('name'),'language':v.get('language')})
    return out
def c_voice_id():
    if 'id' in _CV:return _CV['id']
    vid=os.environ.get('CARTESIA_VOICE','')
    if not vid:
        vs=c_voices()
        pick=[v for v in vs if 'tornike' in (v.get('name') or '').lower()] or vs
        if not pick:raise RuntimeError('no cartesia ka voices')
        vid=pick[0]['id']
    _CV['id']=vid;return vid
CEMO=[None]
def cartesia_mp3(text,vid=None):
    nw=len(re.findall(r'[ა-ჰ]+',text));spd=float(os.environ.get('CARTESIA_SHORT','0.72')) if (nw<=2 and not text.startswith('პასუხი')) else float(os.environ.get('CARTESIA_SPEED','0.95'))
    body=json.dumps({'model_id':CMODEL,'transcript':text,'voice':{'id':vid or c_voice_id()},'language':'ka','output_format':{'container':'mp3','sample_rate':44100,'bit_rate':128000},'generation_config':dict({'speed':spd},**({'emotion':CEMO[0]} if CEMO[0] else {}))}).encode()
    rq=urllib.request.Request('https://api.cartesia.ai/tts/bytes',data=body,headers=c_hdr())
    try:return urllib.request.urlopen(rq,timeout=60).read()
    except urllib.error.HTTPError as e:raise RuntimeError('cartesia %s %s'%(e.code,e.read()[:200].decode('utf8','ignore')))
@app.get('/cvoices')
async def cvoices(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    if not CKEY:raise HTTPException(503,'CARTESIA_KEY not set')
    try:return await asyncio.to_thread(c_voices)
    except Exception as e:raise HTTPException(502,str(e)[:300])
GST=[None]
GM=[None]
GSTYLE_D=os.environ.get('GEM_STYLE','Natural, clear and fluent, with a calm steady pace. Read words smoothly as a whole with natural flowing rhythm; never spell out or break words into syllables.')
GSTYLE_KA=os.environ.get('GEM_STYLE_KA','A native Georgian speaker from Tbilisi reading driving-theory exam text to a student: natural, clear Georgian at a calm, steady pace. Pronounce every consonant and every word ending fully and distinctly, especially case endings such as -ს, -ებს, -ით, -ზე, -თან and consonant clusters; never drop, swap or soften a sound. Take special care with these six Georgian consonants, exactly as a native speaker says them, naturally and without exaggeration: ძ = voiced dz (never ზ or ც); წ = ejective ts with no puff of air (never ც); ჭ = ejective ch with no puff of air (never ჩ), for example in საჭე, საჭის, საჭესთან; შ = full, clear sh (never ს); ხ = rough back-of-the-throat kh (never ჰ or ქ), clearly audible also at the very end of a word: დიახ ends with a full, distinct ხ; ყ = ejective deep in the throat, further back than კ (never კ, ქ or ხ). Read words smoothly as a whole; never spell out or break words into syllables. Every sentence, every answer number and every answer is a finished plain statement of fact: the pitch relaxes slightly on the last syllable, but that syllable stays as loud, as long and as clearly articulated as the others. Inside each sentence the pitch glides gently and steadily downward from the first word to the last; no single word is emphasised with a jump or a high peak in pitch, above all not the last three words. Keep one even, calm tone from the first sentence to the last: the same pitch level, loudness and pace for every sentence. Start each new sentence at the same moderate pitch as the one before it, never with a sudden high or energetic start, and never drop very low at the end. The voice stays clear, full and warm all the time, also at the end of a sentence and on every answer number (პასუხი ერთი, პასუხი ორი, პასუხი სამი): no vocal fry, no creaky, rough, flat or robot-like low voice; the end only relaxes softly and still falls. After each sentence make a clear pause, then say each answer number, a very short pause, and the answer, also with falling pitch. Keep the same voice, volume and pace from the first word to the last, and stop cleanly right after the last word.')   # owner request 2026-12-28
GTTS_MODELS=[os.environ.get('GEM_TTS_MODEL') or 'gemini-3.8-flash-tts','gemini-3.8-flash-lite-tts','gemini-3.1-flash-tts-preview']
GKMODE=['auto'];GKUSED=['']
def _gerr(e):
    m=str(e)
    if GM[0] and re.search(r'429|daily|limit|quick-fail|RESOURCE_EXHAUSTED',m,re.I):return HTTPException(429,'limit: '+GM[0])
    return HTTPException(502,'gemini: '+m[:250])
def _as_wav(b):
    # some Gemini TTS models (e.g. 3.1 preview) return raw 24 kHz 16-bit mono PCM instead of WAV: wrap it so ffmpeg can read it
    if b[:4] in (b'RIFF',b'RF64') or b[:4]==b'OggS' or b[:3]==b'ID3' or b[:2]==b'\xff\xfb':return b
    import wave as _w,io as _io
    bio=_io.BytesIO()
    with _w.open(bio,'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(24000);f.writeframes(b)
    return bio.getvalue()
def gem_wav(text,voice='Kore',fr=False):
    # French: free key first (mode auto), only free (mode free) or only main/paid key (mode paid). Georgian always main key.
    if GKMODE[0]=='ana_free':
        # Ana's own free-tier key (GEMINI_KEY_2_FREE); never falls back to any other key
        k4=os.environ.get('GEMINI_KEY_2_FREE','')
        if not k4:raise RuntimeError('GEMINI_KEY_2_FREE is not set')
        w=_gem_wav(text,voice,k4,True);GKUSED[0]='ana_free';return _as_wav(w)
    if GKMODE[0]=='ana':
        # manually chosen second person's own paid key (GEMINI_KEY_2); no automatic switching to or from other keys
        k3=os.environ.get('GEMINI_KEY_2','')
        if not k3:raise RuntimeError('GEMINI_KEY_2 is not set')
        w=_gem_wav(text,voice,k3,False);GKUSED[0]='ana';return _as_wav(w)
    k2=os.environ.get('GEMINI_KEY_FR','');mode=GKMODE[0] if fr else 'paid'
    if fr and mode=='free' and not (k2 and k2!=GKEY):raise RuntimeError('free key (GEMINI_KEY_FR) is not set')
    if fr and k2 and k2!=GKEY and mode!='paid':
        try:
            w=_gem_wav(text,voice,k2,True);GKUSED[0]='free';return _as_wav(w)
        except Exception as _e:
            if mode=='free':raise RuntimeError('free key limit: '+str(_e)[:120])
            print('GEMINI_KEY_FR failed, using main key:',str(_e)[:120],flush=True)
    w=_gem_wav(text,voice,GKEY,False);GKUSED[0]='paid';return _as_wav(w)
GT=[]
MCD={}
def ebs_note(text):
    """owner request 2027-01-01: Gemini swallows or blurs the ending -ებს (also -ობს, -აბს, -იბს). The words of THIS text are named, so the order is concrete."""
    w=[]
    for x in re.findall(r'[ა-ჰ]+(?:-[ა-ჰ]+)*',text):
        if re.search(r'[აეიოუ]ბს$',x) and x not in w:w.append(x)
    if not w:return ''
    return (' Most important for this text: words ending in -ებს (or -ობს, -აბს, -იბს) keep the whole ending. Say it as one smooth, natural syllable with all three sounds audible: a full open vowel ე, then a real voiced ბ with the lips closing, then a clear ს. '
            'The ending has the same loudness and length as the rest of the word; it is never swallowed, whispered, devoiced or cut short, never turned into -ეს, -ევს, -ეფს, -ერს or -ემს, never followed by an extra vowel, and never split off or exaggerated. '
            'This matters most when the word is the last one before a pause: only the pitch falls there, the loudness does not. Words of this kind here: '+', '.join(w[:24])+'.')
def yn_note(text):
    """owner request 2027-01-01: the short answers დიახ and არა must be said well. Only when the text really has them as answers."""
    a=set(re.findall(r'(?:^|[,.:;!\n])\s*(დიახ|არა)(?=\s*(?:[.,:;!\n]|$))',text))
    if not a:return ''
    r=' The one-word answers in this text are complete, calm statements: each gets its full natural length, the same loudness and warmth as the sentences around it, and an even, level tone: the pitch stays at the same middle height of the voice through the whole word and only settles slightly at the very end. დიახ and არა are said at the same pitch, the same loudness and the same pace as each other, every time they occur, as if one recording were repeated: no answer is higher, lower, brighter or more important than another, and the voice never shows which answer is right. Never a jump up, never a deep drop; never rushed, clipped, whispered, drawled, sung, emphasised, surprised or asking. They begin cleanly, with no click, breath or hard glottal knock before them, and sound the same every time.'
    if 'დიახ' in a:r+=' დიახ is two smooth syllables, დი-ახ, said as one word: a clear voiced დ, a short ი, then an open full ა that carries the word, then a distinct rough ხ that is audible to its end but not long or hissing; never დია, დიაჰ, დიაქ, დიეხ or დიყ.'
    if 'არა' in a:r+=' არა is two even syllables, ა-რა, said as one word: an open ა, one light tap of the tongue for რ, then a full open ა as clear as the first and not cut off; never არ, აა, ალა, არააა or არაჰ.'
    return r
def num_note(text):
    """owner request 2027-01-02: in ticket 31 the number of the answer often rose like a question (სამი, ოთხი) or was flat and robot-like."""
    a=list(dict.fromkeys(re.findall(r'პასუხი (ერთი|ორი|სამი|ოთხი|ხუთი|ექვსი)(?![ა-ჰ])',text)))
    if not a:return ''
    return (' The labels '+', '.join('პასუხი '+x for x in a)+' are all announced in exactly the same way: a calm statement that names the answer. The pitch is highest on პასუხი and comes down gently on the number, and the last vowel ი of the number is the lowest point of the label. '
            'The number never rises, never hangs in the air as in a list that goes on, never sounds like a question; this holds for every label, also for the second, the third and the very last one. '
            'The number is still said with a living, warm, full voice, as loud as პასუხი: not flat, not monotone, not creaky, not robotic.')
def _gem_wav(text,voice,KEY,quick):
    GSTYLE=(GST[0] or (GSTYLE_KA if re.search('[ა-ჰ]',text) else GSTYLE_D))+' Read exactly the written text and nothing else: do not add any words, filler sounds such as ah, uh or mm, laughter, breaths, sighs or emotional expressions. Keep a neutral, even, matter-of-fact tone.'+ebs_note(text)+yn_note(text)+num_note(text)
    import base64,time
    errs=[]
    _t0=time.time()
    def _log(tag):
        GT.append('%s:%.1f'%(tag,time.time()-_t0));print('GEMTIME',tag,round(time.time()-_t0,1),'s len',len(text),flush=True)
    def b_int(m,st):
        item={'type':'text','text':text}
        if st:item['speech_metadata']={'style':GSTYLE}
        return 'https://generativelanguage.googleapis.com/v1beta/interactions',{'model':m,'input':[{'type':'user_input','content':[item]}],'response_format':{'type':'audio'},'generation_config':{'speech_config':[{'voice':voice}]}}
    def b_pre(m,st):
        if m.startswith('gemini-2.5-pro'):
            item={'type':'text','text':'Read the text after the colon aloud exactly as written, with no added words, filler sounds, laughter, breaths or emotions. Speak in a calm, plain, everyday conversational voice with natural flat intonation and a steady brisk pace. Move from one sentence to the next without stopping, keeping the whole text as one continuous flow. '+(GST[0]+' ' if GST[0] else '')+'Text: '+text}
            return 'https://generativelanguage.googleapis.com/v1beta/interactions',{'model':m,'input':[{'type':'user_input','content':[item]}],'response_format':{'type':'audio'},'generation_config':{'speech_config':[{'voice':voice}]}}
        item={'type':'text','text':'Read the text after the colon aloud exactly as written. Do not add any words, filler sounds, laughter, breaths or emotions, and do not read this instruction. Keep a neutral, even, matter-of-fact tone. '+(GST[0]+' ' if GST[0] else '')+'Text: '+text}
        return 'https://generativelanguage.googleapis.com/v1beta/interactions',{'model':m,'input':[{'type':'user_input','content':[item]}],'response_format':{'type':'audio'},'generation_config':{'speech_config':[{'voice':voice}]}}
    def b_gen(m,st):
        p={'text':text}
        if st:p['speechMetadata']={'style':GSTYLE}
        return 'https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'%m,{'contents':[{'role':'user','parts':[p]}],'generationConfig':{'responseModalities':['AUDIO'],'speechConfig':{'voiceConfig':{'prebuiltVoiceConfig':{'voiceName':voice}}}}}
    for m in ([GM[0]] if GM[0] else GTTS_MODELS):
        if MCD.get((KEY[-4:],m),0)>time.time():errs.append(m+': daily limit (skipped)');continue
        for name,bf,st in (('gen+style',b_gen,True),('int+prefix',b_pre,False),('int',b_int,False)):
          if MCD.get((KEY[-4:],m),0)>time.time():break
          if name=='int+prefix' and m.startswith('gemini-3.8'):continue
          for _try in (0,1):
            url,body=bf(m,st)
            rq=urllib.request.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json','x-goog-api-key':KEY})
            try:
                r=json.loads(urllib.request.urlopen(rq,timeout=90).read())
                if 'candidates' in r:
                    data=r['candidates'][0]['content']['parts'][0]['inlineData']['data'];GEM_OK[0]=m+' '+name
                    _log('ok '+m[-10:]+' '+name)
                    return base64.b64decode(data)
                for stp in r.get('steps',[]):
                    for c in stp.get('content',[]):
                        if c.get('data'):GEM_OK[0]=m+' '+name;return base64.b64decode(c['data'])
                errs.append(m+' '+name+': no audio');break
            except urllib.error.HTTPError as e:
                msg=e.read()[:160].decode('utf8','ignore').replace('\n',' ');errs.append('%s %s %s: %s'%(m,name,e.code,msg));_log('E%s %s'%(e.code,name))
                if quick and e.code in (429,403,400):raise RuntimeError('quick-fail %s'%e.code)
                if e.code==429 and re.search(r'per day|daily',msg,re.I):MCD[(KEY[-4:],m)]=time.time()+1800;break
                if e.code==429 and _try==0:time.sleep(21);continue
                if e.code in (429,503):time.sleep(4)
                break
            except Exception as e:errs.append(m+' '+name+': '+str(e)[:80]);break
    raise RuntimeError(' | '.join(errs)[:900])
GEM_OK=['']
F0LOG=['']
def wav_to_pcm(wav,sr=22050):
    r=subprocess.run(['ffmpeg','-y','-loglevel','error','-i','pipe:0','-f','s16le','-ar',str(sr),'-ac','1','pipe:1'],input=wav,capture_output=True,check=True)
    return np.frombuffer(r.stdout,dtype=np.int16)
def stretch_pcm(a,sr,speed):
    if abs(speed-1)<0.01:return a
    r=subprocess.run(['ffmpeg','-y','-loglevel','error','-f','s16le','-ar',str(sr),'-ac','1','-i','pipe:0','-af','atempo=%.3f'%speed,'-f','s16le','-ar',str(sr),'-ac','1','pipe:1'],input=a.tobytes(),capture_output=True,check=True)
    return np.frombuffer(r.stdout,dtype=np.int16)
def f0_med(a,sr):
    x=a.astype(np.float32);n=int(sr*0.04);h=int(sr*0.02);lo=int(sr/400);hi=int(sr/80);fs=[]
    for i in range(0,len(x)-n-hi,h):
        f=x[i:i+n+hi];fr=f[:n]
        if np.sqrt(np.mean(fr**2))<500:continue
        ac=np.array([np.dot(fr,f[l:l+n]) for l in range(lo,hi)]);e=np.dot(fr,fr)+1e-6
        k=int(np.argmax(ac))
        if ac[k]/e>0.5:fs.append(sr/(lo+k))
    return float(np.median(fs)) if len(fs)>=5 else 0.0
def pitch_shift(a,sr,r):
    p=subprocess.run(['ffmpeg','-y','-loglevel','error','-f','s16le','-ar',str(sr),'-ac','1','-i','pipe:0','-af','asetrate=%d,atempo=%.5f,aresample=%d'%(int(sr*r),1/r,sr),'-f','s16le','-ar',str(sr),'-ac','1','pipe:1'],input=a.tobytes(),capture_output=True,check=True)
    return np.frombuffer(p.stdout,dtype=np.int16)
def trim_sil(a,sr,th=500,keep=0.04):
    nz=np.flatnonzero(np.abs(a.astype(np.int32))>th)
    if len(nz)==0:return a
    k=int(sr*keep);return a[max(0,nz[0]-k):nz[-1]+k]
def mp3_to_pcm(mp3,sr=22050):
    r=subprocess.run(['ffmpeg','-y','-loglevel','error','-i','pipe:0','-f','s16le','-ar',str(sr),'-ac','1','pipe:1'],input=mp3,capture_output=True,check=True)
    return np.frombuffer(r.stdout,dtype=np.int16)
@app.post('/tts2')
async def tts2(req:Request):
    # experimental: same input as /tts, but voiced by Microsoft Edge neural Georgian voices (ka-GE-EkaNeural / ka-GE-GiorgiNeural)
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    return await tts2_core(await req.json())
def shorten_pauses(a,sr,frac=0.28,minlen=0.30):
    # Gemini voices: long pauses are shortened by ~28% (owner choice 2026-12-20)
    try:
        fr=int(0.01*sr);n=len(a)//fr
        if n<10:return a
        rms=np.array([np.sqrt(np.mean(a[i*fr:(i+1)*fr].astype(np.float64)**2)) for i in range(n)])
        sil=rms<(10**(-33/20)*32768*0.7);out=[];i=0
        while i<n:
            j=i
            if sil[i]:
                while j<n and sil[j]:j+=1
                if i>0 and j<n and (j-i)*0.01>minlen:
                    cut=int((j-i)*frac);st=i+((j-i)-cut)//2
                    out.append(a[i*fr:st*fr]);out.append(a[(st+cut)*fr:j*fr])
                else:out.append(a[i*fr:j*fr])
            else:
                while j<n and not sil[j]:j+=1
                out.append(a[i*fr:j*fr])
            i=j
        out.append(a[n*fr:])
        return np.concatenate(out).astype(np.int16)
    except Exception:return a
async def tts2_core(b):
    q=b.get('q') or {}
    q.setdefault('g',[])
    for g in q['g']:g.setdefault('o',[])
    voice=b.get('voice') or 'ka-GE-EkaNeural';rate=b.get('rate') or '+0%'
    ps=KA.parts_of(q);GT.clear();GKUSED[0]='paid'
    if voice.startswith('gemini'):ps=[(kk,re.sub(r'\s*:\s*$','.',t) if kk in ('q','s') and isinstance(t,str) else t) for kk,t in ps]  # colon at end of the question read as rising question intonation
    if voice.startswith('gemini') and str(q.get('fr') or '').startswith('Seul la nuit, en agglom'):   # 17·27 only: Gemini says 'ფარერს' for 'ფარებს' (owner request 2026-12-26)
        ps=[(kk,t.replace('ფარებს','ფარ-ებს') if isinstance(t,str) else t) for kk,t in ps]
    if not ps:raise HTTPException(400,'no text')
    if len(ps)>40:raise HTTPException(400,'too long')
    SR=22050;ch=[];pkinds=[];ptexts=[]
    if voice.startswith('gemini') and os.environ.get('GEM_ALL','1')=='1':
        gv=voice.split(':',1)[1] if ':' in voice else 'Kore';gsp=float(os.environ.get('GEM_SPEED','1.0'))
        alltxt=' '.join(KA.fin(halves(strip_paren(t))) for kk,t in ps)
        pkinds=[kk for kk,t in ps];ptexts=[KA.fin(halves(strip_paren(t))) for kk,t in ps]
        try:w=await asyncio.to_thread(gem_wav,alltxt,gv)
        except Exception as e:raise _gerr(e)
        ch.append(stretch_pcm(trim_sil(wav_to_pcm(w,SR),SR),SR,gsp));ch.append(np.zeros(int(SR*0.2),dtype=np.int16));ps=[]
    for kk,t in ps:
        txt=KA.fin(halves(strip_paren(t)))
        if voice.startswith('gemini'):
            gv=voice.split(':',1)[1] if ':' in voice else 'Kore';gsp=float(os.environ.get('GEM_SPEED','1.0'));pcs=[]
            try:
                for ph in split_ph(txt):
                    w=await asyncio.to_thread(gem_wav,ph,gv)
                    pcs.append(trim_sil(wav_to_pcm(w,SR),SR));pcs.append(np.zeros(int(SR*CP/gsp),dtype=np.int16))
            except Exception as e:raise _gerr(e)
            ch.append(stretch_pcm(np.concatenate(pcs[:-1]),SR,gsp));ch.append(np.zeros(int(SR*PAUSE[kk]*0.8),dtype=np.int16));continue
        if voice.startswith('cartesia'):
            vid=voice.split(':',1)[1] if ':' in voice else None;sub=split_ph(txt);pcs=[]
            try:
                for ph in sub:
                    m3=await asyncio.to_thread(cartesia_mp3,ph,vid)
                    if len(m3)<500:raise RuntimeError('empty audio')
                    pcs.append(trim_sil(mp3_to_pcm(m3,SR),SR))
            except Exception as e:raise HTTPException(502,'cartesia: '+str(e)[:200])
            f0s=[f0_med(p,SR) for p in pcs];vf=[f for f in f0s if f>0]
            if len(vf)>1:
                mf=float(np.median(vf))
                for ii,(p,f) in enumerate(zip(pcs,f0s)):
                    if f>0:
                        r_=1.0
                        if f>mf*1.08:r_=max(0.88,1-(1-mf/f)*0.7)   # only bring unusually HIGH phrases down, gently
                        if r_<0.98:pcs[ii]=pitch_shift(p,SR,r_)
            F0LOG[0]=' '.join('%d'%f for f in f0s)
            rm=[float(np.sqrt(np.mean(p.astype(np.float64)**2))) or 1.0 for p in pcs];tg=float(np.median(rm));out_=[]
            for ii_,(p,r_) in enumerate(zip(pcs,rm)):
                g=min(1.6,max(0.5,tg/r_)) if len(rm)>1 else 1.0
                p=np.clip(p.astype(np.float32)*g,-32768,32767).astype(np.int16)
                if os.environ.get('C_LIM','1')=='1' and ii_<len(sub) and len(re.findall(r'[ა-ჰ]+',sub[ii_]))<=2:p=soft_limit(p,SR)
                out_.append(p);out_.append(np.zeros(int(SR*CP),dtype=np.int16))
            ch.append(np.concatenate(out_[:-1]));ch.append(np.zeros(int(SR*PAUSE[kk]*0.8),dtype=np.int16));continue
        txt=re.sub(r'^(პასუხი [ა-ჰ]+), ',r'\1 - ',txt)   # edge voices: small audible pause after the answer label
        try:mp3=await asyncio.to_thread(edge_mp3,txt,voice,rate)
        except Exception as e:raise HTTPException(502,('cartesia: ' if voice.startswith('cartesia') else 'edge-tts: ')+str(e)[:200])
        if len(mp3)<500:raise HTTPException(502,'edge-tts: empty audio')
        ch.append(trim_sil(mp3_to_pcm(mp3,SR),SR));ch.append(np.zeros(int(SR*PAUSE[kk]*0.8),dtype=np.int16))
    arr=np.concatenate(ch[:-1]).astype(np.float32);arr=(arr*(0.92*32767/(np.abs(arr).max() or 1))).astype(np.int16)
    if voice.startswith('gemini'):arr=shorten_pauses(arr,SR)
    pgap='-';_nf='-'
    if pkinds:
        try:
            import pauses
            if voice=='gemini:Kore' and os.environ.get('PASTE','0')=='1':   # off: one take, one timbre (owner, 2026-12-30)
                arr,_np=pauses.clean_parebs(arr,SR,pkinds,ptexts)
                if _np:print('PAREBS replaced',_np,flush=True)
            arr,_nb=pauses.no_breaths(arr,SR,ptexts)
            arr,_ng=pauses.glued_breaths(arr,SR);_nb+=_ng
            if _nb:print('BREATHS removed',_nb,flush=True)
        except Exception as e:print('BREATHS',e,flush=True)
        try:
            import falls
            _t1=time.time()
            if os.environ.get('SOFTEN','1')=='1':arr,_nf=falls.no_questions(arr,SR,pkinds,ptexts)   # PSOLA on the last syllable only (owner, 2026-12-30)
            else:   # only look, never touch the voice
                _nf=0;falls.LEFT.clear();falls.LEFT.extend(t for k,t,s,e in falls.segs(arr,SR,pkinds,ptexts) if falls.rising(falls.probe(arr,SR,s,e),k))
            print('FALLS lowered',_nf,round(time.time()-_t1,1),'s',flush=True)
        except Exception as e:print('FALLS',e,flush=True)
    _ql=[];_bk='-';_wn=[]
    if pkinds:
        try:
            import bank,falls
            _ql=list(falls.LEFT)
            if os.environ.get('PASTE','0')!='1':raise RuntimeError('paste off')
            arr,_b1,_b2=bank.put(arr,SR,pkinds,ptexts,voice);_bk='%d/%d'%(_b1,_b2);_ql=[t for t in _ql if _b2!=0 or t.rstrip('.').strip() not in bank.SETW];print('BANK placed/left',_bk,flush=True)
        except Exception as e:print('BANK',e,flush=True)
    if pkinds and any(x+y=='os' for x,y in zip(pkinds,pkinds[1:])):
        try:
            import pauses
            arr,pgap=pauses.widen(arr,SR,pkinds,ptexts)
        except Exception as e:pgap='err';print('PAUSES',e,flush=True)
    if pkinds:
        try:   # last pass: the widened pauses and the pasted words must be clean too
            import pauses
            arr,_nl=pauses.glued_breaths(arr,SR);print('BREATHS last pass',_nl,flush=True)
        except Exception as e:print('BREATHS',e,flush=True)
        try:   # the owner's exact pauses (2026-12-30); only silence is changed
            arr,_gl=pauses.setgaps(arr,SR,pkinds,ptexts);print('GAPS',_gl,flush=True)
        except Exception as e:print('GAPS',e,flush=True)
    if voice.startswith('gemini'):
        try:   # no mouth clicks in the pauses, the same loudness for every voice (owner, 2026-12-30)
            import pauses
            arr,_cl=pauses.declick(arr,SR)
            if pkinds and os.environ.get('AUTOFIX','1')=='1':
                try:
                    import auto
                    _t1=time.time();arr,_af=auto.gen(arr,SR,pkinds,ptexts);print('AUTOFIX',_af,round(time.time()-_t1,1),'s',flush=True)
                    _ql=[t for t in _ql if not any(str(f).startswith('tone ') and t.rstrip('. ').endswith(f[5:]) and t.startswith('პასუხი') for f in _af)]      # repaired numbers are no longer reported
                except Exception as e:print('AUTOFIX',e,flush=True)
            arr,_lg=pauses.level(arr,SR);print('CLICKS',_cl,'LEVEL',_lg,'dB',flush=True)
        except Exception as e:print('LEVEL',e,flush=True)
    if pkinds:
        try:
            import check
            _t1=time.time();_wn=check.report(arr,SR,pkinds,ptexts,voice,pgap,_ql);print('CHECK',_wn,round(time.time()-_t1,1),'s',flush=True)
        except Exception as e:print('CHECK',e,flush=True)
    arr=np.concatenate([np.zeros(int(SR*.15),dtype=np.int16),arr])
    with tempfile.NamedTemporaryFile(suffix='.m4a',delete=False) as tf:out=tf.name
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','s16le','-ar',str(SR),'-ac','1','-i','pipe:0']+((['-af','asetrate=22050*1.05,aresample=22050,atempo=0.952,equalizer=f=3500:t=h:w=1500:g=3,loudnorm=I=-16']) if voice=='ka-GE-EkaNeural' else [])+['-c:a','aac','-b:a','48k','-ar','22050','-movflags','+faststart',out],input=arr.tobytes(),check=True)
    data=open(out,'rb').read();os.unlink(out)
    h=hashlib.sha1(('e|'+voice+'|'+'|'.join(KA.fin(t) for _,t in ps)).encode()).hexdigest()[:12]
    return Response(data,media_type='audio/mp4',headers={'X-Hash':h,'X-Dur':'%.1f'%(len(arr)/SR),'X-Parts':str(len(ps)),'X-Lang':'ka','X-Engine':'edge','X-Pause':str(pgap),'X-Fall':str(_nf),'X-Bank':_bk,'X-Warn':urllib.parse.quote('; '.join(_wn)) or '-','X-Gem':GEM_OK[0] or '-','X-Gt':('|'.join(GT) or '-')[:500],'X-Gk':GKUSED[0] or '-','X-Gm':(GEM_OK[0] or '-').split(' ')[0],'X-F0':F0LOG[0] or '-'})
def soft_limit(p,sr):
    # gently tame loud vowel peaks of very short phrases ("დიახ"), then restore the original loudness
    try:
        r0=float(np.sqrt(np.mean(p.astype(np.float64)**2))) or 1.0
        r=subprocess.run(['ffmpeg','-y','-loglevel','error','-f','s16le','-ar',str(sr),'-ac','1','-i','pipe:0','-af','acompressor=threshold=0.10:ratio=4:attack=3:release=60:makeup=1','-f','s16le','-ar',str(sr),'-ac','1','pipe:1'],input=p.tobytes(),capture_output=True,check=True)
        q=np.frombuffer(r.stdout,dtype=np.int16)
        if len(q)<sr*0.1:return p
        r1=float(np.sqrt(np.mean(q.astype(np.float64)**2))) or 1.0
        return np.clip(q.astype(np.float32)*(r0/r1),-32768,32767).astype(np.int16)
    except Exception:return p
_HF={'1':'ერთ','2':'ორ','3':'სამ','4':'ოთხ'}
def halves(t):
    # 1,5 / 2,5 / 3,5 / 4,5 -> ერთ/ორ/სამ/ოთხნახევარი BEFORE Gemini can expand it to 'ორისა და ნახევარი'
    if not isinstance(t,str):return t
    t=re.sub(r'(?<![\d,])([1-4]),50?\s*ტ(?:-([ა-ჰ]+))?(?![ა-ჰ])',lambda m:_HF[m.group(1)]+'ნახევარი ტონა'+(m.group(2) or ''),t)
    return re.sub(r'(?<![\d,])([1-4]),50?(?![\d])(?!\s*(?:მ|კგ|სთ|წთ|წმ|ლ|km|cm|mm|kg)(?![ა-ჰA-Za-z]))',lambda m:_HF[m.group(1)]+'ნახევარი',t)
_FRL={'A':'ა','B':'ბე','C':'სე','D':'დე','E':'ე','F':'ეფ','G':'ჟე','H':'აშ','I':'ი','J':'ჟი','K':'კა','L':'ელ','M':'ემ','N':'ენ','O':'ო','P':'პე','Q':'კიუ','R':'ერ','S':'ეს','T':'ტე','U':'იუ','V':'ვე','W':'დუბლვე','X':'იქს','Y':'იგრეკ','Z':'ზედ'}
_ABW={'GPS':'ჯი-პი-ეს','SMS':'ეს-ემ-ეს','ISOFIX':'იზოფიქსი','SAMU':'სამიუ','STOP':'სტოპი','OUI':'უი','NON':'ნონ','CO2':'ცე-ო-ორი','CO₂':'ცე-ო-ორი'}
_N19=['ნული','ერთი','ორი','სამი','ოთხი','ხუთი','ექვსი','შვიდი','რვა','ცხრა','ათი','თერთმეტი','თორმეტი','ცამეტი','თოთხმეტი','თხუთმეტი','თექვსმეტი','ჩვიდმეტი','თვრამეტი','ცხრამეტი']
_N20=['','ოც','ორმოც','სამოც','ოთხმოც']
def ka_num99(n):
    if n<20:return _N19[n]
    k,r=divmod(n,20)
    return _N20[k]+('ი' if r==0 else 'და'+_N19[r])
def ka_units(t):
    # 0,10 მგ/ლ-ია -> ნული მთელი ათი მეასედი მილიგრამი ლიტრზეა (owner request 2026-12-25); 'ლ' = ლიტრი
    if not isinstance(t,str):return t
    def unit(u,suf):
        if suf in ('დან','მდე'):return ('მილიგრამ' if u in ('მგ','mg') else 'გრამ')+('იდან' if suf=='დან' else 'ამდე')+' ლიტრზე'
        return ('მილიგრამი' if u in ('მგ','mg') else 'გრამი')+' ლიტრზე'+('ა' if suf=='ია' else '')
    def dec(m):
        a,b,u,suf=m.group(1),m.group(2),m.group(3),m.group(4)
        den={1:'მეათედი',2:'მეასედი',3:'მეათასედი'}[len(b)]
        return ka_num99(int(a))+' მთელი '+ka_num99(int(b))+' '+den+' '+unit(u,suf)
    t=re.sub(r'(?<![\d,])(\d{1,2}),(\d{1,3})\s*(მგ|mg|გ|g)\s*/\s*(?:ლ|l|L)(?:-([ა-ჰ]+))?(?![ა-ჰA-Za-z])',dec,t)
    return re.sub(r'(?<![ა-ჰA-Za-z])(მგ|mg|გ|g)\s*/\s*(?:ლ|l|L)(?:-([ა-ჰ]+))?(?![ა-ჰA-Za-z])',lambda m:unit(m.group(1),m.group(2)),t)
def ka_ops(t):
    if not isinstance(t,str):return t
    W={'+':'პლიუს','−':'მინუს','×':'გამრავლებული'}
    def sym(m):
        w=W[m.group(1)];suf=m.group(3)
        return ' '+w+(suf if suf and suf!='ი' else '')+' '
    t=re.sub(r'([+−×])([“”"])?(?:-([ა-ჰ]+))?',sym,t)
    t=re.sub(r'(?<=\d)\s+-\s+(?=\d)',' მინუს ',t)
    t=re.sub(r'(?<=\d)\s*x\s*(?=\d)',' გამრავლებული ',t)
    return t
def ka_abbr(t):
    if not isinstance(t,str):return t
    def rd(w):
        if w in _ABW:return _ABW[w]
        return '-'.join(_FRL.get(c,c) for c in w)
    def f(m):
        w,q,suf=m.group(1),m.group(2) or '',m.group(3)
        r=rd(w)
        if suf and suf!='ი':r=(r[:-1] if (w in _ABW and r.endswith('ი')) else r)+suf
        return r+q
    return re.sub(r'(?<![A-Za-z])([A-Z]{2,8}[2₂]?)([“”"])?(?:-([ა-ჰ]+))?(?![A-Za-z])',f,t)
def strip_paren(t):
    # remove parenthesised Latin abbreviations/words, e.g. (GPS), („AAC“), (airbag) - they must never be read aloud
    if not isinstance(t,str):return t
    t=re.sub(r'\s*\([^()]*\)','',t)   # anything in ( ) is never read aloud (owner request 2026-12-22)
    t=ka_units(t)
    t=ka_ops(t)
    t=ka_abbr(t)   # Latin abbreviations are read out letter by letter, outside the quotes too (owner request 2026-12-23)
    return re.sub(r'\s{2,}',' ',t).strip() or t
FRV={'fr_denise':'fr-FR-DeniseNeural','fr_henri':'fr-FR-HenriNeural','fr_vivienne':'fr-FR-VivienneMultilingualNeural','fr_remy':'fr-FR-RemyMultilingualNeural','fr_eloise':'fr-FR-EloiseNeural','fr_kore':'gemini:Kore','fr_charon':'gemini:Charon','fr_zephyr':'gemini:Zephyr'}
async def fr_voice_core(q,voice):
    q.setdefault('g',[])
    for g in q['g']:g.setdefault('o',[])
    ps=[(kk,(re.sub(r'\s*\([^)]*\)','',t).strip() or t)) for kk,t in FR.parts_of(q)]
    if not ps:raise HTTPException(400,'no text')
    SR=22050;ch=[]
    if voice.startswith('gemini'):
        gv=voice.split(':',1)[1];txt=' '.join(FR.fin(t) for _,t in ps)
        GST[0]="Clear, calm, natural French, like an experienced driving-exam reader: steady measured pace, distinct short pauses between the question and each answer, never rushed."
        try:w=await asyncio.to_thread(gem_wav,txt,gv,True)
        except Exception as e:raise _gerr(e)
        finally:GST[0]=None
        ch.append(trim_sil(wav_to_pcm(w,SR),SR));ch.append(np.zeros(int(SR*0.2),dtype=np.int16))
    else:
        for kk,t in ps:
            _tx=FR.fin(t)
            if kk=='o':_tx=re.sub(r'^Réponse ([A-F]),',r'Réponse, \1,',_tx)   # comma after "Réponse" removes the breathy "h" before the letter (owner choice 2026-12-23)
            try:mp3=await asyncio.to_thread(edge_mp3,_tx,voice,'-5%')
            except Exception as e:raise HTTPException(502,'edge-tts: '+str(e)[:200])
            ch.append(trim_sil(mp3_to_pcm(mp3,SR),SR));ch.append(np.zeros(int(SR*PAUSE[kk]*(1.3 if kk in 'qso' else 1.0)),dtype=np.int16))
    arr=np.concatenate(ch[:-1]).astype(np.float32);arr=(arr*(0.92*32767/(np.abs(arr).max() or 1))).astype(np.int16)
    if voice.startswith('gemini'):
        arr=shorten_pauses(arr,SR)
        try:
            import pauses
            arr,_ng=pauses.glued_breaths(arr,SR);print('BREATHS removed (fr)',_ng,flush=True)
        except Exception as e:print('BREATHS',e,flush=True)
    arr=np.concatenate([np.zeros(int(SR*.15),dtype=np.int16),arr])
    with tempfile.NamedTemporaryFile(suffix='.m4a',delete=False) as tf:out=tf.name
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','s16le','-ar',str(SR),'-ac','1','-i','pipe:0',*(['-filter:a','atempo=0.96'+((',highpass=f=80,equalizer=f=1000:t=q:w=1.4:g=-2,equalizer=f=3500:t=q:w=1:g=2.5,equalizer=f=8000:t=q:w=1:g=1.5,acompressor=threshold=-18dB:ratio=2.5,loudnorm=I=-18') if 'Vivienne' in voice else '')] if not voice.startswith('gemini') else []),'-c:a','aac','-b:a','48k','-ar','22050','-movflags','+faststart',out],input=arr.tobytes(),check=True)
    data=open(out,'rb').read();os.unlink(out)
    h=hashlib.sha1(('f|'+voice+'|'+'|'.join(FR.fin(t) for _,t in ps)).encode()).hexdigest()[:12]
    return Response(data,media_type='audio/mp4',headers={'X-Hash':h,'X-Dur':'%.1f'%(len(arr)/SR),'X-Lang':'fr','X-Engine':'frv','X-Gk':GKUSED[0] or '-','X-Gm':(GEM_OK[0] or '-').split(' ')[0]})
RID={}
@app.post('/tts')
async def tts(req:Request):
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    b=await req.json();rid=str(b.get('rid') or '')[:64]
    if not rid:return await _tts(b)
    # the same request sent again (slow network, timeout) gets the same recording: the owner's daily limit is not spent twice
    now=time.time()
    for k in [k for k,(t,_) in RID.items() if now-t>900]:RID.pop(k,None)
    while len(RID)>24:RID.pop(next(iter(RID)))
    t=RID.get(rid,(0,None))[1]
    if t is None or (t.done() and (t.cancelled() or t.exception())):
        t=asyncio.create_task(_tts(b));RID[rid]=(now,t)
    else:print('RID reused',flush=True)
    r=await asyncio.shield(t)
    return Response(r.body,media_type=r.media_type,headers={k:v for k,v in r.headers.items() if k.lower().startswith('x-')})
async def _tts(b):
    q=b.get('q') or {}
    GST[0]=b.get('gstyle') or None
    GKMODE[0]=b.get('gkey') if b.get('gkey') in ('free','paid','ana','ana_free') else 'auto';GKUSED[0]=''
    GM[0]=b.get('gmodel') or None
    GEM_OK[0]=''
    CEMO[0]=b.get('cemo') or os.environ.get('CARTESIA_EMOTION') or ('neutral' if b.get('voice')=='khatia' else None)
    NZ[0]=(float(b['ns']),float(b.get('nw',0.5))) if b.get('ns') is not None else None
    q.setdefault('g',[])
    for g in q['g']:g.setdefault('o',[])
    lang='fr' if b.get('lang')=='fr' else 'ka'
    if lang=='ka' and b.get('voice') in ('eka','giorgi','tornike','sandro','khatia','ketevan','nino','tamari'):
        return await tts2_core({'q':q,'voice':{'eka':'ka-GE-EkaNeural','giorgi':'ka-GE-GiorgiNeural','nino':'gemini:Kore','tamari':'gemini:Zephyr','tornike':'cartesia','sandro':'cartesia:feecae48-b6de-4ad8-b199-388acfd5dc48','khatia':'cartesia:c585af93-f9ba-42b8-9b5d-2a03c0b5cc51','ketevan':'cartesia:69698d61-9d25-424b-97de-871e62c59da6'}[b['voice']],'rate':{'eka':'-5%','giorgi':'+0%'}.get(b['voice'],'+6%')})
    if lang=='fr' and b.get('voice') in FRV:return await fr_voice_core(q,FRV[b['voice']])
    M_=FR if lang=='fr' else KA
    ps=M_.parts_of(q);fin=M_.fin
    if not ps:raise HTTPException(400,'no text')
    if len(ps)>40:raise HTTPException(400,'too long')
    ps=[(kk,halves(strip_paren(t))) for kk,t in ps] if lang=='ka' else ps   # drop (GPS) / („AAC“) etc. BEFORE Gemini can transliterate it
    if lang=='fr':ps=[(kk,(re.sub(r'\s*\([^)]*\)','',t).strip() or t)) for kk,t in ps]   # French voice never reads text in parentheses
    ps0=ps
    if lang=='ka' and b.get('norm') and os.environ.get('GNORM','0')=='1':
        try:
            nt=await asyncio.to_thread(gnorm,[t for _,t in ps]);ps=[(k,n) for (k,_),n in zip(ps,nt)]
        except Exception:ps=ps0
    ch=[];SR=22050
    for pi_,(kk,t) in enumerate(ps):
        _ft=fin(t)
        if lang=='ka':_ft=re.sub(r'(?<![ა-ჰ])წუთით(?![ა-ჰ])','წუთ-ით',_ft)   # owner choice 2026-12-23 (Natia reads it best this way)
        if lang=='ka' and b.get('kfix',1):_ft=_ft.replace('კილომეტრ','კილო მეტრ').replace(' კილო მეტრ',', კილო მეტრ')
        cs=split_ph(_ft,bool(b.get('whole'))) if (lang=='ka' and not b.get('legacy')) else [_ft]
        opt=False;yn=False
        if lang=='ka' and kk=='o' and not b.get('legacy'):
            _m=re.match(r'^(პასუხი [ა-ჰ]+),\s+(.+)$',_ft)
            if _m and len(re.findall(r'[ა-ჰ]+',_m.group(2)))<3:yn=True   # short answer stays glued to the label but is read slower, so it is not rushed
            if _m and len(re.findall(r'[ა-ჰ]+',_m.group(2)))>=3:cs=[_m.group(1)+',',_m.group(2)];opt=True   # short answers (დიახ / არა) stay glued to the label as before   # Natia: answer label, short pause, then the answer text, both read slightly slower (like Nino)
        hasnum=lang=='ka' and not b.get('legacy') and bool(re.search(r'\d',ps0[pi_][1] if pi_<len(ps0) else t))
        for ci,c in enumerate(cs):
            SR,a=seg(lang,c,(hasnum and ('კილო მეტრ' not in c)) or yn,b.get('legacy') or False);ch.append(a)
            if ci<len(cs)-1:ch.append(np.zeros(int(SR*(0.30 if opt else 0.10 if cs[ci+1].startswith('კილო მეტრ') else (0.45 if c.rstrip()[-1:] in '.?!' else (0.30 if c.rstrip()[-1:] in ':;' else CP)))),dtype=np.int16))
        ch.append(np.zeros(int(SR*PAUSE[kk]),dtype=np.int16))
    arr=np.concatenate(ch[:-1]).astype(np.float32);arr=(arr*(0.92*32767/(np.abs(arr).max() or 1))).astype(np.int16)
    arr=np.concatenate([np.zeros(int(SR*.15),dtype=np.int16),arr])
    with tempfile.NamedTemporaryFile(suffix='.m4a',delete=False) as tf:out=tf.name
    subprocess.run(['ffmpeg','-y','-loglevel','error','-f','s16le','-ar',str(SR),'-ac','1','-i','pipe:0',*(['-filter:a','atempo=%s'%(os.environ.get('KA_TEMPO','0.96') if lang=='ka' else os.environ.get('FR_TEMPO','0.97'))] if (float(os.environ.get('KA_TEMPO','0.96') if lang=='ka' else os.environ.get('FR_TEMPO','0.97'))!=1.0) else []),'-c:a','aac','-b:a','48k' if lang=='ka' else '32k','-ar','22050','-movflags','+faststart',out],input=arr.tobytes(),check=True)
    data=open(out,'rb').read();os.unlink(out)
    h=hashlib.sha1('|'.join(fin(t) for _,t in ps0).encode()).hexdigest()[:12]
    return Response(data,media_type='audio/mp4',headers={'X-Hash':h,'X-Dur':'%.1f'%(len(arr)/SR),'X-Parts':str(len(ps)),'X-Lang':lang})

from fastapi.responses import JSONResponse
@app.exception_handler(RuntimeError)
async def _rt_err(request,exc):
    m=str(exc)
    if GM[0] and re.search(r'429|daily|quick-fail|RESOURCE_EXHAUSTED',m,re.I):
        return JSONResponse({'detail':'limit: '+GM[0]},status_code=429,headers={'Access-Control-Allow-Origin':'*'})
    return JSONResponse({'detail':m[:300]},status_code=500,headers={'Access-Control-Allow-Origin':'*'})
@app.post('/gtts')
async def gtts(req:Request):
    # experimental: Gemini TTS probe. body {text, voice, model, api:'int'|'gen'}
    if not KEY or req.headers.get('x-key')!=KEY:raise HTTPException(401,'bad key')
    if not GKEY:raise HTTPException(503,'GEMINI_KEY not set')
    b=await req.json();text=str(b.get('text') or '')[:600];voice=b.get('voice') or 'Kore';model=b.get('model') or 'gemini-3.8-flash-tts';api=b.get('api') or 'int'
    import base64
    def go():
        if api=='int':
            body={'model':model,'input':[{'type':'user_input','content':[{'type':'text','text':text}]}],'response_format':{'type':'audio'},'generation_config':{'speech_config':[{'voice':voice}]}}
            rq=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/interactions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','x-goog-api-key':GKEY})
            r=json.loads(urllib.request.urlopen(rq,timeout=120).read())
            for st in r.get('steps',[]):
                for c in st.get('content',[]):
                    if c.get('data'):return base64.b64decode(c['data'])
            raise RuntimeError('no audio: '+json.dumps(r)[:300])
        _p={'text':text}
        if b.get('style'):_p['speechMetadata']={'style':str(b['style'])[:900]}   # one-off styled phrase (exam video instructions)
        body={'contents':[{'role':'user','parts':[_p]}],'generationConfig':{'responseModalities':['AUDIO'],'speechConfig':{'voiceConfig':{'prebuiltVoiceConfig':{'voiceName':voice}}}}}
        rq=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent'%model,data=json.dumps(body).encode(),headers={'Content-Type':'application/json','x-goog-api-key':GKEY})
        r=json.loads(urllib.request.urlopen(rq,timeout=120).read())
        pcm=base64.b64decode(r['candidates'][0]['content']['parts'][0]['inlineData']['data'])
        return pcm
    try:data=await asyncio.to_thread(go)
    except urllib.error.HTTPError as e:raise HTTPException(502,'gemini %s %s'%(e.code,e.read()[:400].decode('utf8','ignore')))
    except Exception as e:raise HTTPException(502,str(e)[:400])
    return Response(data,media_type='application/octet-stream',headers={'X-Len':str(len(data))})
