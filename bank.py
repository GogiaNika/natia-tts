# Fixed recordings of the short words that repeat in every ticket ("პასუხი ერთი…ოთხი", "დიახ", "არა"), one set per voice.
# Taken from the owner's own earlier recordings and approved by him on 2026-12-29. They replace the freshly generated ones,
# so they always sound the same. If the place of a word is not certain, that word is left exactly as it was.
import numpy as np,os
from pauses import _rms
from falls import segs
_B={}
SETS={'gemini:Kore':'bank_nino.npz','gemini:Zephyr':'bank_tamari.npz'}
SETW=('პასუხი ერთი','პასუხი ორი','პასუხი სამი','პასუხი ოთხი','დიახ','არა')
def _load(v):
    if v not in _B:
        z=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),SETS[v]));_B[v]={str(w):z['x%d'%i].astype(np.float32) for i,w in enumerate(z['words'])}
    return _B[v]
def put(a,sr,kinds,texts,voice):
    """returns (audio, replaced, left)"""
    if voice not in SETS or sr!=22050:return a,0,0
    W=_load(voice);S=segs(a,sr,kinds,texts);want=[(t.rstrip('.').strip(),s,e) for k,t,s,e in S if k in 'la' and t.rstrip('.').strip() in W]
    if not want:return a,0,(0 if S else -1)
    n=110;r=_rms(a,n);ref=np.percentile(r,90);lim=.012*ref
    # one loudness for the whole recording: the level of the voiced parts of its sentences
    b=a.astype(np.float32);v=r[r>.12*ref];g=float(np.clip(np.sqrt((v**2).mean())/_lev(W),.3,3));out=[];p=0;ok=left=0
    for w,s,e in want:
        i0=i=int(s*sr/n);j=min(len(r),int(round(e*sr/n)))
        while i>0 and r[i-1]>lim and i0-i<16:i-=1
        if i>2 and r[max(0,i-6):i].max()>2*lim:      # no real silence before the word: cut at the quietest point
            u=max(0,i0-16);i=u+int(np.argmin(r[u:i0+3]))
            if r[i]>.05*ref:left+=1;continue
        # step over a short closure to a detached last consonant ("დიახ")
        k=j
        while k<len(r) and k-j<50 and (r[k]>lim or (r[k:k+12]>lim).any()):k+=1
        if k<len(r)-6 and r[k:k+6].max()>2*lim:
            k=j+int(np.argmin(r[j:j+10]))
            if r[k]>.05*ref:left+=1;continue
        j=k;d=(j-i)*n/sr;L=len(W[w])/sr
        # the piece must have the right length and really sound like this word; otherwise it is not touched
        if not .6*L<d<1.65*L or i*n<p or _dist(b[i*n:j*n],W[w])>1.7:left+=1;continue
        x=W[w]*g;m=float(np.abs(x).max());x=x*min(1,32000/m) if m else x
        q=b[p:i*n].copy();h=min(66,len(q))
        if h:q[-h:]*=np.linspace(1,0,h)
        if p and h:q[:h]*=np.linspace(0,1,h)
        out+=[q,x];p=j*n;ok+=1
    q=b[p:].copy();h=min(66,len(q))
    if p and h:q[:h]*=np.linspace(0,1,h)
    out.append(q);return np.clip(np.concatenate(out),-32767,32767).astype(np.int16),ok,left
def _lev(W):
    v=np.concatenate([_rms(x,110) for x in W.values()]);ref=np.percentile(v,90);v=v[v>.12*ref];return float(np.sqrt((v**2).mean()))
def _mel(x,sr=22050):
    n=512;h=220;w=np.hanning(n);X=np.array([np.abs(np.fft.rfft(x[i:i+n]*w))**2 for i in range(0,len(x)-n,h)]);f=np.fft.rfftfreq(n,1/sr);ed=700*(10**(np.linspace(np.log10(1+100/700),np.log10(1+7000/700),26))-1)
    M=np.array([X[:,(f>=ed[i])&(f<max(ed[i+2],ed[i]+90))].sum(1) for i in range(24)]).T;L=np.log(M+1e-6);return L-L.mean()
def _dist(x,y):
    """how different two short recordings sound (time-warped spectrum distance; the same word in this voice is about 0.7-1.4)"""
    if len(x)<1200:return 9
    a=_mel(x);b=_mel(y);d=np.sqrt(((a[:,None]-b[None])**2).mean(2)).tolist();n,m=len(a),len(b);P=[0]+[1e9]*m
    for i in range(n):
        Q=[1e9]*(m+1)
        for j in range(m):Q[j+1]=d[i][j]+min(P[j],P[j+1],Q[j])
        P=Q
    return P[m]/(n+m)
