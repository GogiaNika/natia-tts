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
    W=_load(voice);S=segs(a,sr,kinds,texts);want=[(t.rstrip('.').strip(),s,e,x) for x,(k,t,s,e) in enumerate(S) if k in 'la' and t.rstrip('.').strip() in W]
    if not want:return a,0,(0 if S else -1)
    n=110;r=_rms(a,n);ref=np.percentile(r,90);lim=.012*ref
    # one loudness for the whole recording: the level of the voiced parts of its sentences
    b=a.astype(np.float32);v=r[r>.12*ref];g=float(np.clip(np.sqrt((v**2).mean())/_lev(W),.3,3));out=[];p=0;left=0;PL=[]
    # all places where a piece can start / end: the edges of the quiet runs (20 ms and longer)
    q=r<=2*lim;N=len(r);ST=[];EN=[];t=0
    while t<N:
        if q[t]:
            u=t
            while u<N and q[u]:u+=1
            if u-t>=4:EN.append(t);ST.append(u)
            t=u
        else:t+=1
    if N and not q[0]:ST.insert(0,0)
    if N and not q[-1]:EN.append(N)
    for w,s,e,sx in want:
        i0=int(s*sr/n);j0=min(N,int(round(e*sr/n)));L=len(W[w])/n
        # besides the pauses, the quietest point right at the estimated border may be used (word glued to its neighbour)
        A=[x for x in ST if abs(x-i0)<=110];Z=[x for x in EN if abs(x-j0)<=110]
        if not any(abs(x-i0)<=8 for x in A):
            u=max(0,i0-16);x=u+int(np.argmin(r[u:i0+3]));A+=[x] if r[x]<=.05*ref else []
        if not any(abs(x-j0)<=8 for x in Z) and j0<N:
            x=j0+int(np.argmin(r[j0:j0+10]));Z+=[x] if r[x]<=.05*ref else []
        T=[]
        for i in A:
            for j in Z:
                if .72*L<j-i<1.45*L and i*n>=p:T.append((_dist(b[i*n:j*n],W[w])+.0015*(abs(i-i0)+abs(j-j0)),i,j))
        # the whole word must be found and must really sound like this word; otherwise nothing is touched
        if not T or min(T)[0]>1.6:left+=1;continue
        _,i,j=min(T);p=j*n;PL.append([w,i,j,sx])
    # the end of the old word must not stay behind the fixed recording ("პასუხი ერთი-თი")
    at={x[3]:x for x in PL};mute=[];drop=set()
    for w,i,j,sx in PL:
        if S[sx][0]!='l' or sx+1>=len(S) or S[sx+1][0]!='a':continue
        nx=at.get(sx+1)
        if nx:                                          # between the label and its answer there is no other word
            if sum(y-x for x,y in _bursts(r[j:nx[1]],.045*ref))<60:mute.append((j,nx[1]))
            else:drop|={sx,sx+1}                        # too much voice there: something is not certain, keep both words as they were
            continue
        e=min(N,int(S[sx+1][3]*sr/n)+20);B=_bursts(r[j:e],.045*ref)
        if len(B)>1 and B[0][0]<24 and B[0][1]-B[0][0]<64 and B[1][0]-B[0][1]>=26:drop.add(sx)   # a piece of the old word is left: keep the whole old word instead
    for i,j in mute:
        if j>i:b[i*n:j*n]=0
    ok=0;p=0;left+=len(drop)
    for w,i,j,sx in PL:
        if sx in drop:continue
        x=W[w]*g;m=float(np.abs(x).max());x=x*min(1,32000/m) if m else x
        q=b[p:i*n].copy();h=min(66,len(q))
        if h:q[-h:]*=np.linspace(1,0,h)
        if p and h:q[:h]*=np.linspace(0,1,h)
        out+=[q,x];p=j*n;ok+=1
    q=b[p:].copy();h=min(66,len(q))
    if p and h:q[:h]*=np.linspace(0,1,h)
    out.append(q);return np.clip(np.concatenate(out),-32767,32767).astype(np.int16),ok,left
def _bursts(r,lim):
    """voiced pieces (15 ms and longer; holes under 25 ms are closed) as (start, end) in 5 ms steps"""
    R=[];i=0;m=r>lim
    while i<len(m):
        if not m[i]:i+=1;continue
        j=i
        while j<len(m) and m[j:j+5].any():j+=1
        if j-i>=3:R.append((i,j))
        i=j
    return R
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
