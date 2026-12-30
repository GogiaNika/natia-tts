# Georgian Gemini voice: the texts contain no questions, so a sentence must never end with a rising (question) melody.
# Finds a last syllable whose pitch jumps up and lowers only that syllable (owner request 2026-12-28)
import numpy as np
from pauses import align,split_label,_rms
def _f0(x,sr):
    import pyworld as pw
    f,t=pw.harvest(x,sr,f0_floor=80,f0_ceil=420,frame_period=5);return pw.stonemask(x,f,t,sr),t
def _acf(x,sr,n,hop=.005):
    """second, independent pitch track (normalised autocorrelation, 5 ms step); 0 where the voice is creaky or noisy"""
    W=int(.028*sr);l0=int(sr/420);l1=int(sr/80);p=np.pad(x,(W//2,W+l1+1));o=np.zeros(n);L=np.arange(l0,l1)
    for i in range(n):
        j=int(i*hop*sr);u=p[j:j+W]-p[j:j+W].mean();e=(u*u).sum()
        if e<1e-5:continue
        q=np.lib.stride_tricks.sliding_window_view(p[j+l0:j+l1+W-1],W);q=q-q.mean(1,keepdims=True)
        r=(q@u)/np.sqrt(e*(q*q).sum(1)+1e-12);m=r.max()
        if m<.65:continue
        k=int(np.flatnonzero((r>.9*m)&(r>=np.roll(r,1))&(r>=np.roll(r,-1)))[0]) if ((r>.9*m)&(r>=np.roll(r,1))&(r>=np.roll(r,-1))).any() else int(r.argmax())
        o[i]=sr/L[k]
    return o
def _loud(x,sr,n):
    w=int(.02*sr);p=np.pad(x**2,(w//2,w));c=np.cumsum(np.concatenate([[0],p]));i=(np.arange(n)*.005*sr).astype(int);i=np.minimum(i,len(p)-w-1);return np.sqrt((c[i+w]-c[i])/w)
def probe(a,sr,s,e):
    """last syllable of the sentence a[s:e]: how far its pitch stands above the syllable before it (semitones)"""
    s=max(s,e-1.6);i0=int(max(0,s)*sr);i1=min(len(a),int((e+.05)*sr));x=a[i0:i1].astype(np.float64)/32768
    if len(x)<.22*sr:return None
    f,t=_f0(x,sr);X=np.fft.rfft(x);X[np.fft.rfftfreq(len(x),1/sr)>1000]=0;r=_loud(np.fft.irfft(X,len(x)),sr,len(f));ref=np.percentile(r,92);S=np.convolve(r,np.hanning(9)/np.hanning(9).sum(),'same');V=(f>0);A=_acf(x,sr,len(f));VA=A>0
    # vowel nuclei: loudness peaks with voicing, separated by a clear dip
    P=[]
    for i in range(3,len(S)-3):
        if S[i]>=S[i-3:i+4].max() and S[i]>.22*ref and V[max(0,i-3):i+4].mean()>.6:
            if P and (i-P[-1]<14 or S[P[-1]:i+1].min()>.72*min(S[i],S[P[-1]])):
                if S[i]>S[P[-1]]:P[-1]=i
            else:P.append(i)
    if len(P)<2:return None
    p1,p2=P[-2],P[-1]
    if (len(S)-10-p2)*.005>.45:return None
    k=p1+int(np.argmin(S[p1:p2+1]))
    while k<p2 and not V[k]:k+=1
    c=p2
    while c<len(V) and V[c] and S[c]>.05*ref:c+=1
    b=k
    while b>0 and V[b-1]:b-=1
    if (c-k)*.005<.06:return None
    med=lambda u,w,q=50:np.percentile(A[max(0,u):w][VA[max(0,u):w]],q) if VA[max(0,u):w].sum()>=4 else 0
    # level before: the steady part of the previous vowel (second half) 
    lv=med(p1-2,k) or med(p1-10,k);fh=f[max(0,p1-4):k][V[max(0,p1-4):k]]
    if not lv and len(fh)>=6 and np.percentile(fh,80)/np.percentile(fh,20)<1.25:lv=float(np.median(fh))   # steady but noisy vowel
   
    if not lv:return None
    st=lambda z:12*np.log2(z/lv) if z else 0
    wide=med(max(0,p1-60),k);cov=VA[k:c].mean()
    lv2=min(lv,wide or lv);top=st(med(k+2,c-1,80));end=st(med(max(k,c-9),c));core=st(med(k+1,min(c,p2+8)))
    return dict(i0=i0,i1=i1,x=x,f=f,t=t,k=k,c=c,b=b,lv=lv2,jump=core,end=end,top=top,cov=cov)
def rising(p,k='q'):
    if p is None:return False
    if p['cov']<=.5:return k in 'qs' and p['cov']>.35 and 3<p['jump']<9   # partly voiced last syllable: only a clear, plausible rise (3·34, 2026-12-29)
    return bool(p['jump']>2.8 or p['end']>3.5) if k in 'qs' else bool(p['end']>6)   # numbers and answers: only a clear 'question' rise
def segs(a,sr,kinds,texts):
    K,T=split_label(kinds,texts)
    for lo in (.10,.08,.06,.04):
        z=align(a,sr,T,lo)
        if z and z[1]<=.15:break
    else:return []
    from pauses import sils
    _,b0,e0=sils(a,sr);return list(zip(K,T,[b0]+[v for u,v in z[0]],[u for u,v in z[0]]+[e0]))
def _hnr(x,sr,a,b):
    import parselmouth as pm
    from parselmouth.praat import call
    H=call(pm.Sound(x,sr),'To Harmonicity (cc)',.01,75,.1,1.0);v=[h for t,h in zip(H.xs(),H.values[0]) if a<t<b and h>-50];return float(np.median(v)) if v else 0.
def soften(a,sr,p,k='q',drop=3.0):
    """lower only the raised last syllable by moving its own pitch periods (PSOLA): nothing is re-synthesised, the length stays,
    everything outside stays sample-identical. None when the change would be too big to sound natural (owner request 2026-12-30)"""
    import parselmouth as pm
    from parselmouth.praat import call
    x=p['x'];kk,c=p['k'],p['c'];st=max(p['b'],kk-6)*.005 if kk>p['b'] else kk*.005;en=min(len(x)/sr-.012,c*.005+.04)
    M=call(pm.Sound(x,sr),'To Manipulation',.005,70,420);T=call(M,'Extract pitch tier');n=call(T,'Get number of points')
    P=[(call(T,'Get time from index',i),call(T,'Get value at index',i)) for i in range(1,n+1)]
    lv=min(p['lv'],220);t0=st+.03;t1=max(t0+.05,c*.005);hi=lv*2**(-.4/12);lo=max(80,lv*2**(-drop/12))
    call(T,'Remove points between',0,len(x)/sr)
    for t,f in P:
        g=f
        if st<=t<=en:
            q=hi+(lo-hi)*min(1,max(0,(t-t0)/(t1-t0)));m=min(1,(t-st)/.03);g=max(f**(1-m)*min(f,q)**m,f/2.2)      # never more than about one octave
        call(T,'Add point',t,g)
    call([T,M],'Replace pitch tier');y=call(M,'Get resynthesis (overlap-add)').values[0];y=np.pad(y,(0,max(0,len(x)-len(y))))[:len(x)]
    i,j=int(st*sr),int(en*sr);w=int(.008*sr);m=np.zeros(len(x));m[i:j]=1;m[max(0,i-w):i]=np.linspace(0,1,w)[-min(w,i):] if i else 0;q=m[j:j+w];m[j:j+w]=np.linspace(1,0,w)[:len(q)]
    e0,e1=np.sqrt((x[i:j]**2).mean()),np.sqrt((y[i:j]**2).mean());y=y*np.clip(e0/(e1+1e-9),.7,1.0)
    # a long last vowel without its rise is heard as a double one ("ეხებაა", 27.16): let it die away sooner, as at the end of a statement
    h=int(.005*sr);R=np.array([np.sqrt((x[u:u+2*h]**2).mean()) for u in range(0,len(x)-2*h,h)]);u=min(p.get('c',c),len(R)-1);z0=max(kk,1);pk=z0+int(np.argmax(R[z0:u+1])) if u>z0 else z0
    o=pk
    while o>z0 and R[o-1]>.5*R[pk]:o-=1
    tail=R[min(len(R)-1,c+6):min(len(R),c+22)]
    if (c-o)*.005>.17 and (len(tail)==0 or tail.max()<.12*R[pk]):
        g=np.ones(len(x));q0,q1=int((o*.005+.085)*sr),int((o*.005+.185)*sr);g[q0:q1]=np.cos(np.linspace(0,np.pi/2,q1-q0))[:len(g[q0:q1])]**1.5;g[q1:]=0;y=y*g
        en=len(x)/sr-.012;j=int(en*sr);m[i:j]=1;m[j:]=0;q=m[j:j+w];m[j:j+w]=np.linspace(1,0,w)[:len(q)]
    z=x*(1-m)+y*m
    if _hnr(z,sr,st,c*.005)<_hnr(x,sr,st,c*.005)-3.5:return None      # rough, "croaking" result: keep the original
    b=a.copy();b[p['i0']:p['i1']]=np.where(m>0,np.clip(np.round(z*32768),-32767,32767),a[p['i0']:p['i1']]).astype(np.int16);return b
LEFT=[]   # sentences that still end high after the repair (read by check.py)
def no_questions(a,sr,kinds,texts):
    n=0;LEFT.clear()
    for k,t,s,e in segs(a,sr,kinds,texts):
        if t.rstrip().endswith('?'):continue
        p=probe(a,sr,s,e)
        if rising(p,k):
            ok=None
            for d in (3.0,5.0):
                try:b=soften(a,sr,p,k,d)
                except Exception as e_:print('SOFTEN',e_,flush=True);b=None
                if b is not None and not rising(probe(b,sr,s,e),k):ok=b;break
            if ok is None:LEFT.append(t);continue     # keep the original untouched and warn
            a=ok;n+=1
    return a,n
_ST=[]
def selftest():
    """a synthetic two-syllable tone that rises like a question must come out lowered (used by /health)"""
    if not _ST:
        sr=22050;t=np.arange(int(1.0*sr))/sr;f=np.where(t<.45,130,130+(t-.45)*180);ph=2*np.pi*np.cumsum(f)/sr
        env=np.clip(np.minimum(t/.05,1),0,1)*np.where((t>.42)&(t<.5),.12,1)*np.where(t>.85,0,1);x=sum(np.sin(h*ph)/h for h in range(1,12))*env*.2
        p=dict(i0=0,i1=len(x),x=x,k=100,c=168,b=5,lv=130.);y=soften((x*32768).astype(np.int16),sr,p)
        if y is None:_ST.append('refused')
        else:
            g=_acf(y.astype(float)/32768,sr,200)[120:133];g=g[g>0];_ST.append(bool(len(g) and np.median(g)<140))
    return _ST[0]
