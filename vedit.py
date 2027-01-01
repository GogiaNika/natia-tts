# The owner's own voice editor (2026-12-30): he marks a place on the wave and lowers, shortens, fades, cuts it. Nothing is generated here.
# Operations are applied one after another; a,b are seconds in the sound as it is at that moment.
import subprocess,tempfile,os,base64
import numpy as np
SR=22050
def dec(b):
    with tempfile.NamedTemporaryFile(suffix='.bin',delete=False) as f:f.write(b);p=f.name
    try:r=subprocess.run(['ffmpeg','-loglevel','error','-i',p,'-f','s16le','-ar',str(SR),'-ac','1','pipe:1'],capture_output=True)
    finally:os.unlink(p)
    x=np.frombuffer(r.stdout,dtype=np.int16)
    if len(x)<SR*.2 or len(x)>SR*180:raise ValueError('bad audio')
    return x.astype(np.float64)/32768
def enc(x):
    with tempfile.NamedTemporaryFile(suffix='.m4a',delete=False) as f:p=f.name
    try:
        subprocess.run(['ffmpeg','-y','-loglevel','error','-f','s16le','-ar',str(SR),'-ac','1','-i','pipe:0','-c:a','aac','-b:a','64k','-ar',str(SR),'-movflags','+faststart',p],input=np.clip(np.round(x*32768),-32767,32767).astype(np.int16).tobytes(),check=True);return open(p,'rb').read()
    finally:os.unlink(p)
def _join(p,q,ms=6):
    w=min(int(ms*SR/1000),len(p),len(q))
    if w<2:return np.concatenate([p,q])
    r=np.linspace(0,1,w);return np.concatenate([p[:-w],p[-w:]*(1-r)+q[:w]*r,q[w:]])
def _pts(M):
    from parselmouth.praat import call
    T=call(M,'Extract pitch tier');n=call(T,'Get number of points');return T,[(call(T,'Get time from index',i),call(T,'Get value at index',i)) for i in range(1,n+1)]
def _ctx(x,a,b,pad=.45):
    i=max(0,int((a-pad)*SR));j=min(len(x),int((b+pad)*SR));return i,j,a-i/SR,b-i/SR
def _mix(x,i,j,y,a,b):
    z=x[i:j];y=np.pad(y,(0,max(0,len(z)-len(y))))[:len(z)];m=np.zeros(len(z));u,v=int(a*SR),min(len(z),int(b*SR));m[u:v]=1;w=int(.008*SR)
    lo=max(0,u-w);m[lo:u]=np.linspace(0,1,u-lo);hi=min(len(z),v+w);m[v:hi]=np.linspace(1,0,hi-v)
    o=x.copy();o[i:j]=z*(1-m)+y*m;return o
def low(x,a,b,k):
    """k 1..3: the marked place goes down towards its end like the end of a statement"""
    import parselmouth as pm
    from parselmouth.praat import call
    h=int(.01*SR);c=e1=b                                # the same syllable goes on after the mark: carry the low tone to its end
    while c<min(len(x)/SR-.02,b+.32):
        if np.sqrt((x[int(c*SR):int(c*SR)+h]**2).mean())<.006:e1=c;break
        c+=.01
    i,j,s,e0=_ctx(x,a,b);j=min(len(x),max(j,int((e1+.2)*SR)));e=e1-i/SR;M=call(pm.Sound(x[i:j],SR),'To Manipulation',.005,70,420);T,P=_pts(M)
    B=[f for t,f in P if s-.25<=t<s-.01];I=[f for t,f in P if s<=t<=e]
    if not I:return x
    st=float(np.median(B)) if len(B)>=5 else float(np.median(I));st=min(st,I[0]*1.02);hi=st*2**(-.3/12);lo=max(75,st*2**(-{1:1.5,2:3.5,3:6}[k]/12));call(T,'Remove points between',0,(j-i)/SR)
    for t,f in P:
        if s<=t<=e:q=hi+(lo-hi)*min(1,(t-s)/max(.01,e0-s));m=min(1,(t-s)/.03);f=max(f**(1-m)*min(f*2**(-.5*(k-1)/12),q)**m,f/2.2)
        call(T,'Add point',t,f)
    call([T,M],'Replace pitch tier');y=call(M,'Get resynthesis (overlap-add)').values[0];u,v=int(s*SR),int(e*SR);y=y*np.clip(np.sqrt((x[i:j][u:v]**2).mean()/((y[u:v]**2).mean()+1e-12)),.6,1.1)
    return _mix(x,i,j,y,s,e)
def short(x,a,b,f):
    """the marked place gets shorter (f = what is left of it) without changing its tone"""
    import parselmouth as pm
    from parselmouth.praat import call
    if np.sqrt((x[int(a*SR):int(b*SR)]**2).mean())<.004:      # a pause: take the middle out
        d=(b-a)*(1-f)/2;m=(a+b)/2;return cut(x,m-d,m+d)
    i,j,s,e=_ctx(x,a,b);M=call(pm.Sound(x[i:j],SR),'To Manipulation',.005,70,420);D=call('Create DurationTier','d',0,(j-i)/SR)
    for t,v in((0,1),(max(.0005,s-.0005),1),(s,f),(e,f),(min((j-i)/SR-.0002,e+.0005),1)):call(D,'Add point',t,v)
    call([D,M],'Replace duration tier');y=call(M,'Get resynthesis (overlap-add)').values[0];n=int((e-s)*f*SR);u=int(s*SR)
    return _join(_join(x[:i+u+66],y[u:u+n]),x[i+int(e*SR)-66:])
def cut(x,a,b):return _join(x[:int(a*SR)+66],x[int(b*SR)-66:]) if b-a>.012 else x
def fade(x,a,b):
    """a swelling or double last vowel: strong at the start, then it dies away until the end of the marked place"""
    u,v=int(a*SR),int(b*SR);z=x[u:v].copy();n=len(z);w=int(.02*SR);h=np.hanning(w);e=np.sqrt(np.convolve(x**2,h/h.sum(),'same'))[u:v]+1e-5
    q=np.arange(n)/n;pk=np.percentile(e,85);tg=pk*np.where(q<.2,1,np.cos(np.clip((q-.2)/.8,0,1)*np.pi/2)**1.2);g=np.minimum(tg/e,1.8);r=min(n,int(.012*SR));g[:r]=1+(g[r-1]-1)*np.linspace(0,1,r)
    o=x.copy();o[u:v]=z*g;t=o[v:v+int(.25*SR)];s=np.sqrt(np.convolve(x**2,h/h.sum(),'same'))[v:v+len(t)];k=int(np.argmax(s<.01)) if (s<.01).any() else 0
    if 0<k<int(.16*SR):o[v:v+k]=0      # the rest of the same dying vowel
    return o
def vol(x,a,b,db):
    g=np.ones(len(x));u,v=int(a*SR),int(b*SR);w=int(.012*SR);k=10**(db/20);g[u:v]=k;lo=max(0,u-w);g[lo:u]=np.linspace(1,k,u-lo);hi=min(len(x),v+w);g[v:hi]=np.linspace(k,1,hi-v);y=x*g;p=np.abs(y[lo:hi]).max() if hi>lo else 0
    if p>.95:y[lo:hi]*=.95/p
    return y
def mute(x,a,b):
    g=np.ones(len(x));u,v=int(a*SR),int(b*SR);w=min(int(.006*SR),(v-u)//2);g[u:v]=0;g[u:u+w]=np.linspace(1,0,w);g[v-w:v]=np.linspace(0,1,w);return x*g
def run(x,ops,found=None):
    for o in ops[:60]:
        if o.get('t')=='clean':      # clicks and breaths, found by itself (owner request 2027-01-01)
            import clean
            x,F=clean.clean(x,(o.get('w') or [])[:400],[int(i) for i in (o.get('flip') or [])][:200])
            if found is not None:found[:]=F
            continue
        n=len(x)/SR;a=max(0,float(o['a']));b=min(n-.001,float(o['b']));t=o['t']
        if t=='low':b=min(b,a+3)
        if not(b-a>=.02) or t not in('low','short','cut','fade','vol','mute'):continue
        if t=='low':x=low(x,a,b,int(min(3,max(1,int(o.get('v',2))))))
        elif t=='short':x=short(x,a,b,min(.97,max(.4,float(o.get('v',.85)))))
        elif t=='cut':x=cut(x,a,b)
        elif t=='fade':x=fade(x,a,b)
        elif t=='vol':x=vol(x,a,b,min(9,max(-12,float(o.get('v',-3)))))
        else:x=mute(x,a,b)
    return x
_C={}
def look(x):
    """pieces between pauses, and the last syllable of each with a mark when it goes up like a question"""
    import falls
    h=int(.01*SR);r=np.sqrt(np.add.reduceat(x[:len(x)//h*h]**2,np.arange(0,len(x)//h*h,h))/h);q=r<max(.006,.03*np.percentile(r,95));S=[];i=0
    while i<len(q):
        if q[i]:i+=1;continue
        j=i;g=0
        while j<len(q) and g<24:g=g+1 if q[j] else 0;j+=1
        e=j-g
        if e-i>=8:S.append((i*.01,e*.01))
        i=j
    a=np.clip(np.round(x*32768),-32767,32767).astype(np.int16);out=[]
    for s,e in S:
        d=dict(s=round(s,3),e=round(e,3),up=False,k=round(max(s,e-.3),3),c=round(e,3))
        try:
            ky=hash(a[int(s*SR):int(e*SR)].tobytes());p=_C.get(ky,0)
            if p==0:
                p=falls.probe(a,SR,s,e)
                if p:p={**{q:p[q] for q in('k','c','cov','jump','end')},'i0':p['i0']-int(s*SR)}
                if len(_C)>600:_C.clear()
                _C[ky]=p
            if p:d['k']=round(s+p['i0']/SR+p['k']*.005,3);d['c']=round(min(e,s+p['i0']/SR+p['c']*.005+.03),3);d['up']=bool(falls.rising(p,'a') or (p['cov']>.5 and p['jump']>4))
        except Exception as ex:print('LOOK',ex,flush=True)
        out.append(d)
    return out
def peaks(x,n=200):
    h=SR//n;m=len(x)//h;y=np.abs(x[:m*h]).reshape(m,h).max(1);return np.round(np.minimum(1,y)*99).astype(int).tolist()
def edit(b,ops):
    F=[];x=run(dec(b),ops,F);r=dict(found=[{**q,'a':float(q['a']),'b':float(q['b'])} for q in F],dur=round(len(x)/SR,3),pk=peaks(x),segs=look(x))
    r['aud']=base64.b64encode(enc(x)).decode() if ops else '';return r
