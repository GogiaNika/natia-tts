# "🪄 მთელი ბილეთი" (owner request 2027-01-02): one pass over a ready voice without generating anything.
# 1) clicks and breaths (clean.py, only the sure ones)  2) the number of an answer that goes up like a question is lowered and measured again.
# W = words from the editor: [start, end, first letters, last letters, number word or '']
import numpy as np
SR=22050
def contour(x):
    import parselmouth as pm
    P=pm.Sound(x,SR).to_pitch_ac(time_step=.005,pitch_floor=70,pitch_ceiling=420);return P.xs(),P.selected_array['frequency']
def rise(x,a,b,C=None):
    """-> (half tones the end is above the lowest place inside, half tones the end is above the usual voice) or None"""
    t,f=C or contour(x);h=int(.01*SR);M=np.median(f[f>0]) if (f>0).any() else 0
    if not M:return None
    e=b+.02;g=(t>=a)&(t<=e)&(f>0);lv=np.array([np.sqrt((x[max(0,int(q*SR)-h):int(q*SR)+h]**2).mean()) for q in t[g]])
    if not len(lv):return None
    v=f[g][lv>10**(-34/20)*np.percentile(np.abs(x),99.5)]
    if len(v)<12:return None
    z=[np.median(q) for q in np.array_split(v,5)];return float(12*np.log2(z[4]/min(z[1:4]))),float(12*np.log2(z[4]/M))
def robot(x,N):
    import check
    return [m for m in check.crackle(np.clip(np.round(x*32768),-32767,32767).astype(np.int16),SR,[('l','პასუხი '+str(w[4]),max(0,w[5]),float(w[1])+.1) for w in N]) if m.startswith('რობოტ') or len(N)>1]
def edges(x,a,b):
    """the number ends where the sound ends: after it there is always a pause"""
    h=int(.01*SR);r=np.sqrt(np.add.reduceat(x[:len(x)//h*h]**2,np.arange(0,len(x)//h*h,h))/h);on=r>max(.004,.02*np.percentile(r,95));i=int(min(len(on)-1,(a+b)/2*100))
    for _ in range(20):
        if on[i] or i>=len(on)-1:break
        i+=1
    e=i;k=i
    while k<len(on) and k-e<16 and k<i+80:
        if on[k]:e=k
        k+=1
    return min(a,max(0,(e+1)*.01-.3)),(e+1)*.01
def doubled(x,a,b,C):
    """the meter reads twice the true pitch at the end (a low, slightly rough voice): that is not a rise"""
    t,f=C;k=np.flatnonzero((t>=a)&(t<=b+.07)&(f>0))
    if len(k)<12:return False
    for p,q in zip(k[:-1],k[1:]):
        if q-p<=3 and f[q]/f[p]>1.65:return True
    d=[]
    for i in k[-max(5,len(k)//5):]:
        L=int(round(SR/f[i]));c=int(t[i]*SR);z=x[max(0,c-2*L):c+2*L]
        if len(z)<4*L:continue
        ac=lambda l:float((z[:-l]*z[l:]).sum()/np.sqrt((z[:-l]**2).sum()*(z[l:]**2).sum()+1e-12))
        d.append(max(ac(l) for l in range(2*L-3,2*L+4))-max(ac(l) for l in range(L-2,L+3)))
    return bool(d) and float(np.median(d))>.1
def _lower(x,a,b,w):
    """the softest lowering that is enough and does not sound like a robot"""
    import vedit
    was=bool(robot(x,[w]));best=None
    for k,d in((1,0),(2,0),(3,0),(1,.12),(2,.12)):      # the softest lowering first
        try:y=vedit.low(x,a,min(b+d,len(x)/SR-.01),k)
        except Exception:continue
        q=rise(y,a,b)
        if not q or q[1]>.8 or q[0]>6.5 or (not was and robot(y,[w])):continue
        s=max(0,q[0]-2.5)+max(0,-4.5-q[1])
        if best is None or s<best[1]:best=(y,s)
        if s==0:break
    return (best[0],True) if best else (x,False)
up=lambda r:bool(r) and (r[0]>=6 and r[1]>=3 or r[1]>=6)      # the end is far above the usual voice: also a rise when only the last syllable was marked
def run(x,W):
    import clean,vedit
    W=[w for w in (W or []) if len(w)>=4][:400]
    x,F=clean.clean(x,[w[:4] for w in W]);F=[f for f in F if f['off']];warn=[];C=contour(x);N=[list(w[:5])+[float(W[i-1][0]) if i else float(w[0])-.5] for i,w in enumerate(W) if len(w)>4 and w[4]]
    try:old=robot(x,N)
    except Exception as e:old=[];print('AUTO crackle',e,flush=True)
    for w in N:
        a,b=edges(x,float(w[0]),float(w[1]));r=rise(x,a,b,C)
        if not up(r) or doubled(x,a,b,C):continue
        x,ok=_lower(x,a,b,w)
        if ok:F.append(dict(a=a,b=b,t='tone',n=str(w[4])[:12],off=True,db=round(r[0],1)))
        else:warn.append('კითხვასავით მთავრდება „პასუხი '+str(w[4])[:12]+'“')
    warn+=[m for m in old if m not in warn and not any(f['t']=='tone' and '„პასუხი '+f['n']+'“' in m for f in F)]
    return x,F,warn[:4]
def handle(b,ops,quick):
    """quick 'pk' = only the wave for placing the words; 'auto' = the whole pass"""
    import vedit,base64
    x=vedit.dec(b)
    if quick=='pk':return dict(dur=round(len(x)/SR,3),pk=vedit.peaks(x))
    y,F,w=run(x,(ops[0] if ops else {}).get('w'))
    return dict(found=[{**q,'a':float(q['a']),'b':float(q['b'])} for q in F],warn=w,dur=round(len(y)/SR,3),aud=base64.b64encode(vedit.enc(y)).decode() if F else '')

def gen(arr,sr,kinds,texts):
    """owner request 2027-01-02: a new voice is repaired before it is sent: clicks and breaths at the edges of a sentence, and numbers that rise. Speech itself is not touched, the length stays."""
    import re,clean
    from falls import segs
    S=segs(arr,sr,kinds,texts)
    if not S:return arr,'no segs'
    L=lambda t:re.sub('[^ა-ჰ ]','',t).strip();W=[];N=[]
    for k,t,s,e in S:
        g=L(t).split()
        if not g:continue
        s,e=float(s),float(e);m=min(.2,(e-s)/3);W+=[[s,s+m,g[0][:3],''],[e-m,e,'',g[-1][-3:]]]
        if k=='l' and len(g)==2:N.append((s,e,g[1]))
    x=arr.astype(np.float64)/32768;y,F=clean.clean(x,W);C=contour(y);log=[f"{f['t']}@{f['a']:.2f}" for f in F if f['off']];left=[]
    for s,e,w in N:
        a,b=edges(y,s+.55*(e-s),e);r=rise(y,a,b,C)
        if not up(r) or doubled(y,a,b,C):continue
        y,ok=_lower(y,a,b,[a,b,'','',w,s]);(log if ok else left).append('tone '+w)
    return (np.clip(y,-1,.99997)*32768).round().astype(np.int16),log+['LEFT '+t for t in left]
