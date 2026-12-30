# After-check of a freshly made Georgian recording. Only listens and reports; never regenerates anything (owner request 2026-12-29).
# Limits were measured on 432 of the owner's existing recordings: together they point at the worst few percent.
# It can not hear a mispronounced letter; it finds missing/extra words, glued sentences, question melody and tone jumps.
import re
import numpy as np
from pauses import wlen,_rms
from falls import segs,_acf
TONE={'gemini:Kore':9.0,'gemini:Zephyr':7.2}
def _sp(x,sr):
    if len(x)<400:return 0
    r=_rms(x,sr//100);return float((r>.03*np.percentile(r,90)).sum()*.01)
def _q(t):
    t=t.strip().rstrip('.');return '„'+(t if len(t)<=38 else t[:36].rsplit(' ',1)[0]+'…')+'“'
def swallowed(a,sr,s,e):
    """a sentence ending in -ბს: how many dB the last vowel is below the loudest syllable before it (None = can not tell)"""
    h=int(.01*sr);x=a[int(max(s,e-1.1)*sr):int((e+.05)*sr)].astype(np.float64)/32768;n=len(x)//h
    if n<35:return None
    r=np.array([np.sqrt(np.mean(x[j*h:j*h+h]**2))+1e-6 for j in range(n)]);zc=np.array([np.mean(np.diff(np.sign(x[j*h:j*h+h]))!=0) for j in range(n)]);j=n-1
    while j>0 and not(zc[j]>.3 and r[j]>.02):j-=1
    q=j
    while q>0 and zc[q]>.3:q-=1
    if q<=30:return None
    v=np.where(zc<.25,np.convolve(20*np.log10(r),np.ones(4)/4,'same'),-99.);return float(v[:max(1,q-26)].max()-v[max(0,q-24):q+1].max())
def report(a,sr,kinds,texts,voice,pgap='-',qleft=()):
    S=segs(a,sr,kinds,texts);W=[]
    if not S:return ['ბოლომდე ვერ შევამოწმე, თვითონ მოუსმინე']
    if 's' in str(pgap) and str(pgap)!='skip':W.append('პასუხს შემდეგი წინადადება მიეწება')
    for t in qleft:W.append('კითხვასავით მთავრდება '+_q(t))
    for k,t,s,e in S:      # Gemini often swallows a final -ებს (owner request 2026-12-30)
        if re.search(r'ბს\W*$',t):
            try:d=swallowed(a,sr,s,e)
            except Exception:d=None
            if d is not None and 10<d<40:W.append('ბოლო სიტყვა ჩუმია „'+re.findall(r'[ა-ჰ-]+',t)[-1]+'“')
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
