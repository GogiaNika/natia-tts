# After-check of a freshly made Georgian recording. Only listens and reports; never regenerates anything (owner request 2026-12-29).
# Limits were measured on 432 of the owner's existing recordings: together they point at the worst few percent.
# It can not hear a mispronounced letter; it finds missing/extra words, glued sentences, question melody and tone jumps.
import numpy as np
from pauses import wlen,_rms
from falls import segs,_acf
TONE={'gemini:Kore':9.0,'gemini:Zephyr':7.2}
def _sp(x,sr):
    if len(x)<400:return 0
    r=_rms(x,sr//100);return float((r>.03*np.percentile(r,90)).sum()*.01)
def _q(t):
    t=t.strip().rstrip('.');return '„'+(t if len(t)<=38 else t[:36].rsplit(' ',1)[0]+'…')+'“'
def report(a,sr,kinds,texts,voice,pgap='-',qleft=()):
    S=segs(a,sr,kinds,texts);W=[]
    if not S:return ['ბოლომდე ვერ შევამოწმე, თვითონ მოუსმინე']
    if 's' in str(pgap) and str(pgap)!='skip':W.append('პასუხს შემდეგი წინადადება მიეწება')
    for t in qleft:W.append('კითხვასავით მთავრდება '+_q(t))
    M=[(k,t,s,e,wlen(t),_sp(a[int(s*sr):int(e*sr)],sr)) for k,t,s,e in S];rate=sum(m[5] for m in M)/max(1,sum(m[4] for m in M))
    for k,t,s,e,w,sp in M:
        if w>12 and rate>0:
            z=sp/w/rate
            if z<.70:W.append('ძალიან მოკლეა, სიტყვა შეიძლება აკლია '+_q(t))
            elif z>1.30:W.append('ძალიან გრძელია, ზედმეტი შეიძლება ისმის '+_q(t))
    P=[]
    for k,t,s,e,w,sp in M:
        if k in 'qs' or (k=='a' and w>12):
            x=a[int(s*sr):int(e*sr)].astype(np.float64)/32768;A=_acf(x,sr,int(len(x)/sr/.02),.02);z=A[A>0]
            if len(z)>=6:P.append((12*float(np.log2(np.median(z))),t))
    if len(P)>1:
        lo=min(P);hi=max(P);m=float(np.median([p[0] for p in P]))
        if hi[0]-lo[0]>TONE.get(voice,9):W.append('ტონი იცვლება '+_q((hi if hi[0]-m>=m-lo[0] else lo)[1]))
    return W[:4]
