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
def lower(a,sr,p):
    import pyworld as pw
    x,f,t,k,c=p['x'],p['f'].copy(),p['t'],p['k'],p['c']
    sp=pw.cheaptrick(x,f,t,sr);ap=pw.d4c(x,f,t,sr);g=f.copy()
    # start a little before the syllable when it is glued to the previous one
    glued=k>p['b'];st=max(p['b'],k-8) if glued else k
    lv=min(p['lv'],240)
    for i in range(st,len(f)):
        if f[i]>0:
            if i>=c:g[i]=0;continue
            w=max(0,i-k)/max(1,c-1-k);tg=max(88,lv*2**((-.3-3.0*w)/12));m=min(1,(i-st+1)/8) if glued else 1
            g[i]=f[i]**(1-m)*min(f[i],tg)**m
    y=pw.synthesize(g,sp,ap,sr,5);n=min(len(y),len(x));y=np.pad(y[:n],(0,len(x)-n))
    J=int(st*.005*sr);lo=max(0,J-int(.05*sr));w=int(.0075*sr)
    cut=J if glued else min(range(lo,max(lo+1,J),55),key=lambda j:float((x[j:j+w]**2).mean()))
    if glued:   # join in phase: best match of the two waves near the point
        L=int(.012*sr);best=(-9,0)
        for d in range(-int(.006*sr),int(.006*sr)):
            u=x[cut:cut+L];z=y[cut+d:cut+d+L]
            if len(z)==L:best=max(best,(float((u*z).sum()/np.sqrt((u**2).sum()*(z**2).sum()+1e-12)),d))
        y=np.roll(y,-best[1])
    E=min(len(x),int(c*.005*sr));y*=np.sqrt((x[cut:E]**2).mean()/((y[cut:E]**2).mean()+1e-12))
    xf=int(.01*sr if glued else .006*sr);m=np.zeros(len(x));m[cut:cut+xf]=np.linspace(0,1,len(m[cut:cut+xf]));m[cut+xf:E]=1
    q=m[E:E+2*xf];m[E:E+2*xf]=np.linspace(1,0,2*xf)[:len(q)]     # final unvoiced consonants stay original
    b=a.copy();b[p['i0']:p['i1']]=np.clip((x*(1-m)+y*m)*32768,-32767,32767).astype(np.int16);return b
def rising(p,k='q'):
    if p is None:return False
    if p['cov']<=.5:return k in 'qs' and p['cov']>.35 and 4.5<p['jump']<9   # partly voiced last syllable: only a clear, plausible rise (3·34, 2026-12-29)
    return bool(p['jump']>2.8 or p['end']>3.5) if k in 'qs' else bool(p['end']>6)   # numbers and answers: only a clear 'question' rise
def segs(a,sr,kinds,texts):
    K,T=split_label(kinds,texts)
    for lo in (.10,.08,.06,.04):
        z=align(a,sr,T,lo)
        if z and z[1]<=.15:break
    else:return []
    from pauses import sils
    _,b0,e0=sils(a,sr);return list(zip(K,T,[b0]+[v for u,v in z[0]],[u for u,v in z[0]]+[e0]))
LEFT=[]   # sentences that still end high after the repair (read by check.py)
def no_questions(a,sr,kinds,texts):
    n=0;LEFT.clear()
    for k,t,s,e in segs(a,sr,kinds,texts):
        if t.rstrip().endswith('?'):continue
        p=probe(a,sr,s,e)
        if rising(p,k):
            b=lower(a,sr,p);z=probe(b,sr,s,e)
            if p['cov']<=.5 and (z is None or z['jump']>1):LEFT.append(t);continue   # weak pitch track and no real gain: keep the original, only warn
            a=b;n+=1
            if rising(z,k):LEFT.append(t)
    return a,n
