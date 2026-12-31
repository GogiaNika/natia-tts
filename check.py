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
def crackle(a,sr,S):
    """owner request 2026-12-31: a robot-like voice. (1) the answer number is suddenly said low and flat, (2) a long crackling (creaky) stretch"""
    import parselmouth as pm
    x=a.astype(np.float64)/32768;s=pm.Sound(x,sr);P=s.to_pitch(.01,60,420);t=P.xs();f=P.selected_array['frequency'];H=s.to_harmonicity_cc(.01,70,.1,1.0);hv=np.interp(t,H.xs(),np.where(H.values[0]<-100,-20,H.values[0]))
    ok=(f>0)&(hv>7)
    if ok.sum()<60:return []
    M=float(np.median(f[ok]));W=[]
    for k,tx,b,e in S:
        m=re.match(r'(პასუხი [ა-ჰ]+)',tx)
        if not m:continue
        i=np.where((t>=b+.3)&(t<=min(e,b+1.25)))[0];R=[];c=[]
        for j in i:
            if ok[j] and (not c or j-c[-1]<=2):c.append(j)
            else:
                if len(c)>=14:R.append(c)
                c=[j] if ok[j] else []
        if len(c)>=14:R.append(c)
        for c in R:
            v=f[c];med=float(np.median(v))
            if v[:3].mean()<128 and v.max()<136 and 12*np.log2(np.percentile(v,95)/np.percentile(v,5))<4.6 and 12*np.log2(med/M)<-5.7:W.append('რობოტივით ისმის '+_q(m.group(1)));break
    h=int(.01*sr);n=len(x)//h-4
    if n>50:
        r=np.array([np.sqrt(np.mean(x[i*h:i*h+3*h]**2))+1e-6 for i in range(n)]);db=20*np.log10(r/np.percentile(r,92));z=np.array([np.mean(np.diff(np.sign(x[i*h:i*h+3*h]))!=0)*sr/2 for i in range(n)]);q=np.arange(n)*.01+.015
        c=(db>-17)&(z<1500)&(np.interp(q,t,hv)<6.5)&(np.interp(q,t,f)<150);i=0
        while i<n:
            if not c[i]:i+=1;continue
            j=k=i;g=0
            while j+1<n and g<=3:
                j+=1
                if c[j]:k=j;g=0
                else:g+=1
            if c[i:k+1].sum()>=30:
                y=(i+k)*.005+.015;w=[tx for kk,tx,b,e in S if b-.1<=y<=e+.1];W.append('ხრინწიანი ხმაა '+_q(w[0] if w else 'შუაში'))
            i=k+1
    return W[:2]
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
    try:W[1:1]=crackle(a,sr,S)
    except Exception:pass
    return W[:5]
