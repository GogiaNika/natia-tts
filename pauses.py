# Gemini Georgian voice: finds the gap between an answer and the next sub-question and makes it a clear silent 0.8 s pause (owner request 2026-12-28)
import numpy as np,re
def sils(a,sr,fr=0.01,lo=0.10):
    n0=int(fr*sr);n=len(a)//n0
    rms=np.sqrt(np.mean(a[:n*n0].reshape(n,n0).astype(np.float64)**2,axis=1))
    q=rms<(10**(-33/20)*32768*0.7)
    # tiny clicks / breath blips (<0.13 s and weak) inside silence count as silence
    ref=np.percentile(rms,90);i=0
    while i<n:
        if not q[i]:
            j=i
            while j<n and not q[j]:j+=1
            if (j-i)*fr<=0.12 and rms[i:j].max()<ref*0.35 and i>0 and j<n:q[i:j]=True
            i=j
        else:i+=1
    out=[];i=0
    while i<n:
        if q[i]:
            j=i
            while j<n and q[j]:j+=1
            if i>0 and j<n and (j-i)*fr>=lo:out.append((i*fr,j*fr))
            i=j
        else:i+=1
    nz=np.flatnonzero(~q);return out,nz[0]*fr,(nz[-1]+1)*fr
def wlen(t):
    return sum(1.0 if re.match('[ა-ჰ]',c) else (1.6 if c.isdigit() else 0) for c in t)+1.5
def align(a,sr,texts):
    """time gaps (start,end) between consecutive texts, by dynamic programming on the pauses"""
    S,b,e=sils(a,sr);N=len(texts)
    if len(S)<N-1:return None
    sp=(e-b)-sum(y-x for x,y in S);W=[wlen(t) for t in texts];rate=sp/sum(W)
    st=[b]+[y for x,y in S];en=[x for x,y in S]+[e];M=len(st)
    cum=[0]
    for i in range(M):cum.append(cum[-1]+en[i]-st[i])
    INF=1e9;D=[[INF]*(M+1) for _ in range(N+1)];P=[[0]*(M+1) for _ in range(N+1)];D[0][0]=0
    for p in range(1,N+1):
        ex=W[p-1]*rate
        for j in range(p,M+1):
            for i in range(p-1,j):
                if D[p-1][i]>=INF:continue
                d=cum[j]-cum[i];c=((d-ex)**2)/(ex*0.12)
                if i>0:c-=0.5*min(S[i-1][1]-S[i-1][0],0.6)
                if D[p-1][i]+c<D[p][j]:D[p][j]=D[p-1][i]+c;P[p][j]=i
    r=[];j=M
    for p in range(N,0,-1):
        i=P[p][j]
        if p>1:r.append(S[i-1])
        j=i
    return r[::-1],D[N][M]/N
MINP={'os':0.80}
def widen(a,sr,kinds,texts,minp=MINP):
    """question voice: guarantee a clear, silent pause between an answer and the next sub-question"""
    z=align(a,sr,texts)
    if not z or z[1]>0.15:return a,'skip'
    f=int(.02*sr);keep=int(.06*sr);out=[];p=0;n=0
    for i,(x,y) in enumerate(z[0]):
        m=minp.get(kinds[i]+kinds[i+1])
        if not m:continue
        x=int(x*sr);y=int(y*sr);k=min(keep,(y-x)//2);T=max(int(m*sr),y-x)
        h=a[p:x+k].astype(np.float32);h[-f:]*=np.linspace(1,0,f)[-len(h[-f:]):]
        out+=[h,np.zeros(T-2*k,np.float32)]
        a=a.copy();t=a[y-k:y-k+f].astype(np.float32)*np.linspace(0,1,f);a[y-k:y-k+f]=t.astype(np.int16)
        p=y-k;n+=1
    out.append(a[p:].astype(np.float32));return np.concatenate(out).astype(np.int16),n
