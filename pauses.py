# Gemini Georgian voice: finds the gap between an answer and the next sub-question and makes it a clear slightly longer (0.6 s) pause (owner request 2026-12-28)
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
def align(a,sr,texts,lo=0.10):
    """time gaps (start,end) between consecutive texts, by dynamic programming on the pauses"""
    S,b,e=sils(a,sr,lo=lo);N=len(texts)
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
MINP={'os':0.60}
def widen(a,sr,kinds,texts,minp=MINP):
    # normal pass first; if the place is not certain, look again with finer and finer pause detection
    best=(a,'skip')
    for lo in (.10,.08,.06,.04):
        r=_widen(a,sr,kinds,texts,minp,lo)
        if r[1]!='skip' and 's' not in r[1]:return r
        if best[1]=='skip':best=r
    return best
def _widen(a,sr,kinds,texts,minp,lo0):
    """make the pause between an answer and the next sub-question clear. Nothing is ever deleted: silence is only inserted at the quietest place"""
    # the answer number ("პასუხი ორი") and the answer itself are placed separately, so the pause can not land between them
    K2,T2=split_label(kinds,texts);z=align(a,sr,T2,lo0)
    if not z or z[1]>0.15:return a,'skip'
    n0=int(sr*.01);rms=_rms(a,n0);ref=np.percentile(rms,90);nf=np.percentile(rms[rms>0],3)
    q=rms<max(3*nf,ref*.012);N=len(q);ins=[];bad=0
    for x,y in [g for g,k,k1 in zip(z[0],K2,K2[1:]) if k in 'ao' and k1=='s']:
        lo=int(x*100)-3;hi=int(y*100)+3;R=[]
        # all truly silent runs around the place, stepping over weak final consonants (a detached "s")
        i=max(0,lo)
        while i<N:
            if q[i]:
                k=i
                while k<N and q[k]:k+=1
                R.append((i,k));i=k
            else:
                k=i
                while k<N and not q[k]:k+=1
                hiss=k-i<=26 and rms[i:k].max()<.5*ref and _cen(a[i*n0:k*n0],sr)>3800   # a detached final 's'
                if i>=int(x*100)+2 and not hiss and (k>=N or k-i>16 or rms[i:k].max()>.35*ref):break   # a real word starts here
                i=k
        if not R:bad+=1;continue
        r=max(R,key=lambda u:u[1]-u[0])
        if r[1]-r[0]<8:bad+=1;continue
        tot=(R[-1][1]-r[0])*.01 if len(R)>1 and r is R[-1] else (r[1]-r[0])*.01
        add=minp['os']-tot
        if add>.03:ins.append(((r[0]+r[1])//2*n0,int(add*sr)))
    out=[];p=0
    for c,d in sorted(ins):out+=[a[p:c],np.zeros(d,np.int16)];p=c
    out.append(a[p:]);return np.concatenate(out).astype(np.int16),('%d'%len(ins))+('s%d'%bad if bad else '')
def _rms(a,n0):
    n=len(a)//n0;return np.sqrt((a[:n*n0].reshape(n,n0).astype(np.float64)**2).mean(1))
def _cen(x,sr):
    if len(x)<300:return 0
    s=np.abs(np.fft.rfft(x.astype(np.float64)))**2;f=np.fft.rfftfreq(len(x),1/sr);return float((s*f).sum()/(s.sum()+1e-9))
def split_label(kinds,texts):
    K=[];T=[]
    for k,t in zip(kinds,texts):
        m=re.match(r'^(პასუხი [ა-ჰ]+),\s*(.+)$',t) if k=='o' else None
        if m:K+=['l','a'];T+=[m.group(1)+'.',m.group(2)]
        else:K.append(k);T.append(t)
    return K,T

# --- breaths (owner request 2026-12-28): a weak hissing noise standing alone inside a pause is silenced; words are never touched ---
_CL=re.compile(r'(?:^|[\s„“(\-])[ხშჩფქთჰ][ბგდპტკფთქყჯჩცძწჭ]')
def no_breaths(a,sr,texts):
    # pass 1: normal level; pass 2: very quiet breaths that sit just above/below the normal silence limit
    a,n=_breaths(a,sr,texts,.012);b,m=_breaths(a,sr,texts,.005);return b,n+m
def _breaths(a,sr,texts,qt):
    a=a.copy();n0=int(sr*.01);rms=_rms(a,n0);ref=np.percentile(rms,90);nf=np.percentile(rms[rms>0],3)
    q=rms<(max(3*nf,ref*.012) if qt>.01 else ref*qt);N=len(q);runs=[];i=0;nb=0
    while i<N:
        j=i
        while j<N and q[j]==q[i]:j+=1
        runs.append((bool(q[i]),i,j));i=j
    risky=any(_CL.search(t) for t in texts)
    for z in range(1,len(runs)-1):
        s,i,j=runs[z]
        if s:continue
        bf=runs[z-1][2]-runs[z-1][1];af=runs[z+1][2]-runs[z+1][1]
        if 9<=j-i<=(40 if qt>.01 else 60) and bf>=14 and af>=((12 if risky else 9) if qt>.01 else 6) and (qt>.01 or rms[i:j].max()<.06*ref) and rms[i:j].max()<.18*ref and 1300<_cen(a[i*n0:j*n0],sr)<3400:
            u=max(0,(i-1)*n0);v=min(len(a),(j+1)*n0);f=int(.008*sr);m=np.zeros(v-u,np.float32);m[:f]=np.linspace(1,0,f);m[-f:]=np.linspace(0,1,f)
            a[u:v]=(a[u:v]*m).astype(np.int16);nb+=1
    return a,nb

# --- breaths that touch the next word, or come at the very start (owner request 2026-12-29). Works for French too: needs no text.
# Measured on 2080 recordings: noise without pitch, 120 ms or longer, after a silence, between two loud words.
def glued_breaths(a,sr):
    a,k=loud_breaths(a,sr);a,m=_glued(a,sr);a,t=tail_breaths(a,sr);a,q=pause_gate(a,sr);a,_=hush(a,sr);return a,k+m+t+q
def _glued(a,sr,FL=-50,MD=-44):
    n=int(sr*.01);N=len(a)//n;f0=a[:N*n].astype(np.float32).reshape(-1,n)
    if N<30:return a,0
    r=np.sqrt((f0**2).mean(1));ref=np.percentile(r,90)
    if ref<1:return a,0
    db=20*np.log10(r/ref+1e-6);L=np.flatnonzero(db>-22);B=[]
    P=([(0,L[0])] if L[0]>10 else [])+[(L[i]+1,L[i+1]) for i in range(len(L)-1) if L[i+1]-L[i]>=22]
    for u,v in P:
        i=u
        while i<v:
            if db[i]<=FL:i+=1;continue
            j=i
            while j<v and (db[j]>FL or (j+2<v and db[j+1:j+3].max()>FL)):j+=1
            if i-u>=5 or u==0:
                k=j
                if j>=v:
                    k=j-2
                    while k>i and db[k]>-27:k-=1
                if k-i>=12 and np.median(db[i:k])>=MD and _noise(a[i*n:k*n].astype(np.float32),sr):B.append((i,k,v))
            i=j
    a=a.copy();h=n//2;M=len(a)//h;d=20*np.log10(np.sqrt((a[:M*h].astype(np.float32).reshape(-1,h)**2).mean(1))/ref+1e-6);c=0
    for i,k,v in B:
        s=2*i-3 if i>1 else 0
        while s>0 and d[s-1]<=d[s] and d[s]>-60:s-=1
        on=2*k
        while on<min(M,2*v+4) and d[on]<-22:on+=1
        w=range(2*k,max(2*k+1,on-1));e=next((x for x in w if d[x]<-55),None)
        if e is None:e=min(range(max(s+10,on-18),max(s+11,on)),key=lambda x:d[x])
        if d[e]>-38 or e-s<12:continue                    # no clear edge between the breath and the word: leave it
        m=np.zeros((e-s)*h,np.float32);m[:h]=np.linspace(1,0,h);m[-h:]=np.linspace(0,1,h);a[s*h:e*h]=(a[s*h:e*h]*m).astype(np.int16);c+=1
    return a,c
def loud_breaths(a,sr):
    """a breath louder than the quiet limit above: an island of pure noise with silence on both sides (15·28, 2026-12-29)"""
    n=int(sr*.01);N=len(a)//n
    if N<30:return a,0
    x=a[:N*n].astype(np.float32);r=np.sqrt((x.reshape(-1,n)**2).mean(1));ref=np.percentile(r,90)
    if ref<1:return a,0
    db=20*np.log10(r/ref+1e-6);S=[];i=0;c=0
    while i<N:
        if db[i]<=-45:i+=1;continue
        j=i
        while j<N and (db[j]>-45 or (j+1<N and db[j+1]>-45)):j+=1
        S.append((i,j));i=j
    S=[q for q in S if q[1]-q[0]>=5 or db[q[0]:q[1]].max()>-18];a=a.copy()
    for z in range(len(S)-1):
        i,j=S[z];p=S[z-1][1] if z else 0;q=S[z+1][0];L=i-p;R=q-j;m=db[i:j].max()
        if not 14<=j-i<=70 or not(L>=10 or (L>=7 and R<=12)) or R<2 or not -24<m<=-10 or (z and q-p<30):continue
        h=i+int(np.argmax(db[i:j]))
        if not _noise(x[max(i,h-8)*n:min(j,h+8)*n],sr):continue
        u=max(p,i-5)*n;v=(j+min(2,R-1))*n;f=n//2;w=np.zeros(v-u,np.float32);w[:f]=np.linspace(1,0,f);w[-f:]=np.linspace(0,1,f);a[u:v]=(a[u:v]*w).astype(np.int16);c+=1
    return a,c
def tail_breaths(a,sr,FL=-50,MD=-44,RISE=4):
    """a breath that starts right after a word, without silence before it: the level dips and rises again as pure noise (18·28, 2026-12-29)"""
    n=int(sr*.01);N=len(a)//n
    if N<30:return a,0
    x=a[:N*n].astype(np.float32);r=np.sqrt((x.reshape(-1,n)**2).mean(1));ref=np.percentile(r,90)
    if ref<1:return a,0
    db=20*np.log10(r/ref+1e-6);sm=np.convolve(np.pad(db,1,'edge'),np.ones(3)/3,'valid');L=np.flatnonzero(db>-22);a=a.copy();c=0
    for p,v in zip(L[:-1],L[1:]):
        u=p+1;e=u
        if v-u<22:continue
        while e<v and (db[e]>FL or (e+2<v and db[e+1:e+3].max()>FL)):e+=1
        if e-u<16:continue
        if e>=v:
            e=v-2
            while e>u and db[e]>-27:e-=1
        if e-u<16:continue
        d=u+4+int(np.argmin(sm[u+4:max(u+5,e-10)]))
        if sm[d:e].max()-sm[d]<RISE or e-d<10 or np.median(db[d:e])<MD or not _noise(x[(d+2)*n:e*n],sr):continue
        w=range(e,max(e+1,v-1));k=next((i for i in w if db[i]<-55),None)
        if k is None:k=min(range(max(d+8,v-9),v),key=lambda i:db[i])
        if db[k]>-38:continue
        s=d*n;t=k*n;f=int(.012*sr);g=n//2;m=np.zeros(t-s,np.float32);m[:f]=np.linspace(1,0,f);m[-g:]=np.linspace(0,1,g);a[s:t]=(a[s:t]*m).astype(np.int16);c+=1
    return a,c
def pause_gate(a,sr):
    """what is left: weak air (under -34 dB) anywhere inside a pause of 0.25 s or longer, also with a low rumble in it (17·37, 2026-12-29).
    A short click right after a word (the release of a final consonant) stays."""
    n=int(sr*.01);N=len(a)//n
    if N<30:return a,0
    x=a[:N*n].astype(np.float32);r=np.sqrt((x.reshape(-1,n)**2).mean(1));ref=np.percentile(r,90)
    if ref<1:return a,0
    db=20*np.log10(r/ref+1e-6);L=np.flatnonzero(db>-22);a=a.copy();c=0
    for p,v in zip(L[:-1],L[1:]):
        if v-p-1<25:continue
        s=next((i for i in range(p+3,v) if db[i]<-40),None)
        if s is None:continue
        k=next((i for i in range(v-1,s,-1) if db[i]<-50),None)
        if k is None:k=min(range(max(s+1,v-9),v),key=lambda i:db[i])
        i=s;H=[]                                             # audible pieces inside the pause
        while i<k:
            if db[i]<=-52:i+=1;continue
            j=i
            while j<k and (db[j]>-52 or (j+2<k and db[j+1:j+3].max()>-52)):j+=1
            H.append((i,j));i=j
        H=[(i,j) for i,j in H if j-i>=8 and np.median(db[i:j])>-50.5 and (db[i:j].max()<-34 or (i-p>=15 and (db[i:j]>-34).sum()<=3))]   # a mouth click may start the breath (1·4)
        for i,j in H:
            if i-p<=12:                                      # touches the word: only when it does not simply fade away
                w=db[i:j];d=int(np.argmin(w[:max(1,len(w)//2)]))
                if w[d:].max()-w[d]<4 or len(w)-d<8:continue
                i+=d
            j=min(k,j+1);u=i*n;t=j*n;f=int(.01*sr);g=n//2
            if t-u<3*f:continue
            m=np.zeros(t-u,np.float32);m[:f]=np.linspace(1,0,f);m[-g:]=np.linspace(0,1,g);a[u:t]=(a[u:t]*m).astype(np.int16);c+=1
    return a,c
def hush(a,sr,log=None):
    """every pause of 0.35 s or longer becomes complete silence between the end of one word and the start of the next (1·10, 2026-12-29).
    Kept: the release of a final consonant right after a word, and anything loud and long enough to be speech."""
    n=int(sr*.01);N=len(a)//n
    if N<30:return a,0
    r=np.sqrt((a[:N*n].astype(np.float32).reshape(-1,n)**2).mean(1));ref=np.percentile(r,90)
    if ref<1:return a,0
    db=20*np.log10(r/ref+1e-6);L=np.flatnonzero(db>-22);a=a.copy();c=0
    for p,v in zip(L[:-1],L[1:]):
        if v-p-1<35:continue
        s=next((i for i in range(p+2,v-2) if db[i:i+3].max()<-42),None)
        if s is None:continue
        b=next((i for i in range(s,min(s+16,v)) if db[i]>-38),None)          # release of a final consonant: short burst soon after the word
        if b is not None:
            e=next((i for i in range(b,v) if db[i]<-42),v)
            if e-b<=14 and b-p<=22:s=e
        k=next((i for i in range(v-1,s,-1) if db[i]<-44),None)
        if k is None:continue
        while True:                                                          # first consonant of the next word: a burst (p, k, t) or a hiss before a stop (s-t, c-kh)
            y=next((i for i in range(k,s,-1) if db[i]>-34),None)
            if y is None:break
            x=next((i for i in range(y,s,-1) if db[i]<-44),s)
            if v-y<=10 or (v-y<=16 and y-x>=4):
                k=x
                if k<=s:break
                continue
            break
        if k-s<12:continue
        H=[];i=s
        while i<k:
            if db[i]<=-34:i+=1;continue
            j=i
            while j<k and db[j]>-34:j+=1
            H.append((i,j));i=j
        if any(j-i>=8 for i,j in H):                                         # may be speech: leave it to the other passes
            if log is not None:log.append(('skip',p*.01,v*.01,H))
            continue
        u=(s+1)*n;t=(k-1)*n;f=int(.015*sr);g=int(.01*sr)
        if t-u<3*f:continue
        if log is not None and (H or db[s:k].max()>-46):log.append(('cut',u/sr,t/sr,round(float(db[s+1:k-1].max()),1)))
        m=np.zeros(t-u,np.float32);m[:f]=np.linspace(1,0,f);m[-g:]=np.linspace(0,1,g);a[u:t]=(a[u:t]*m).astype(np.int16);c+=1
    return a,c
def _noise(s,sr):
    F=np.abs(np.fft.rfft(s*np.hanning(len(s))))**2;f=np.fft.rfftfreq(len(s),1/sr);c=(F*f).sum()/(F.sum()+1e-9)
    if not 1200<c<3400:return False
    w=1024;H=[np.abs(np.fft.rfft(s[q:q+w]*np.hanning(w)))**2 for q in range(0,max(1,len(s)-w),256)];M=np.mean(H,0)[5:280]+1e-3
    if np.exp(np.log(M).mean())/M.mean()<=.1:return False
    A=[]
    for q in range(0,len(s)-700,300):
        x=s[q:q+700]-s[q:q+700].mean();y=np.correlate(x,x,'full')[699:];A.append((y[52:280]/((x*x).sum()+1e-6)).max())
    return bool(A) and float(np.median(A))<.30

# --- "ფარებს" at the end of a sentence, Nino (Kore) only: Gemini often swallows the 'ბ'. The word is replaced with the same
# voice's clean recording from 21·23 (owner approved the result in 23·8 on 2026-12-28) ---
_PW=[None]
def clean_parebs(a,sr,kinds,texts):
    K,T=split_label(kinds,texts)
    if sr!=22050 or not any(re.search(r'ფარებს\.$',t) for t in T):return a,0
    z=None
    for lo in (.10,.08,.06,.04):
        z=align(a,sr,T,lo)
        if z and z[1]<=.15:break
    if not z or z[1]>.15:return a,0
    if _PW[0] is None:
        import wave,os
        with wave.open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'parebs_nino.wav')) as w:_PW[0]=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16).astype(np.float32)
    W=_PW[0];_,b0,e0=sils(a,sr);st=[b0]+[v for u,v in z[0]];en=[u for u,v in z[0]]+[e0];n=110;b=a.astype(np.float32);cnt=0
    r=np.sqrt(np.array([(b[i:i+n]**2).mean() for i in range(0,len(b)-n,n)]));w=np.convolve(r,np.ones(3)/3,'same');ref=np.percentile(r,90)
    for t,s,e in sorted(zip(T,st,en),key=lambda x:-x[1]):
        if not re.search(r'ფარებს\.$',t) or e-s<.75:continue
        # the real end of the word: step over the short closure of 'ბ' to include a detached final 'ს'
        E=int(e*sr/n);th=.02*ref;i=E
        while i<len(r) and r[i]<th and i-E<int(.16*sr/n):i+=1
        if i<len(r) and r[i]>=th:
            k=i;gap=0
            while k<len(r) and gap<int(.05*sr/n):
                gap=gap+1 if r[k]<th else 0;k+=1
            k-=gap
            if .04<=(k-i)*n/sr<=.30 and _cen(a[i*n:k*n],sr)>3000:E=k
        e=E*n/sr
        if _cen(a[int((e-.09)*sr):int((e-.02)*sr)],sr)<3000:continue   # does not end with a hissing 'ს': not sure, leave it
        ks=range(max(0,E-int(.62*sr/n)),E-int(.40*sr/n))
        if not len(ks):continue
        j=min(ks,key=lambda q:w[min(q,len(w)-1)])
        if w[j]>.03*ref:continue      # no clean gap before the word: leave it as it is
        s0=j*n;s1=min(len(b),int(e*sr));o=b[s0:s1];x=W*float(np.clip(np.sqrt((o**2).mean()/(W**2).mean()),.6,1.6));f=int(.006*sr)
        pre=b[:s0].copy();h=min(f,len(pre));pre[len(pre)-h:]*=np.linspace(1,0,h);x[:f]*=np.linspace(0,1,f);x[-f:]*=np.linspace(1,0,f)
        post=b[s1:].copy();h=min(f,len(post));post[:h]*=np.linspace(0,1,h)
        b=np.concatenate([pre,x,post]);cnt+=1
    return (np.clip(b,-32767,32767).astype(np.int16),cnt) if cnt else (a,0)

# --- exact pauses between the parts of a Georgian recording (owner's numbers, 2026-12-30) ---
GAPS={'ql':.40,'sl':.40,'la':.35,'al':.45,'yl':.40,'as':.60,'qs':.60}   # y = a one-word answer დიახ / არა
def setgaps(a,sr,kinds,texts):
    """only silence is inserted or removed (complete zeros), never a sample of speech. Returns (audio, [(pair, before, after)])"""
    from falls import segs
    S=segs(a,sr,kinds,texts);n=int(sr*.01);N=len(a)//n
    if len(S)<2 or N<30:return a,[]
    r=_rms(a,n);q=r<.02*np.percentile(r,90);E=[];log=[]
    for (k,t,s,e),(k1,t1,s1,e1) in zip(S,S[1:]):
        w=t.strip(' .');p=('y' if k=='a' and w in('დიახ','არა') and k1=='l' else k)+k1;T=GAPS.get(p)
        if T is None:continue
        lo=max(0,int(e*100)-12);hi=min(N,int(s1*100)+12);R=[];i=lo
        while i<hi:
            if q[i]:
                j=i
                while j<N and q[j]:j+=1
                while i>0 and q[i-1]:i-=1
                R.append((i,j));i=j
            else:i+=1
        if not R:continue
        i,j=max(R,key=lambda u:u[1]-u[0]);L=(j-i)*.01
        if L<.06:continue
        if L<T and L<.14:                              # hardly any silence here: it may be inside a word (26·30 "ა|ქვს", 26·37 "მოძრაო|ბა", 2026-12-30)
            u=i                                        # length of the piece before / after, up to the next real pause
            while u>0 and not q[max(0,u-12):u].all():u-=1
            v=j
            while v<N and not q[v:v+12].all():v+=1
            if (p=='la' and not 68<=i-u<=130) or (k1=='l' and v-j<62) or k1=='s':
                log.append((p,round(L,2),'kept'));continue
        x=a[i*n:j*n]==0;b=c=0;u=0                      # longest stretch of zeros inside
        while u<len(x):
            if x[u]:
                v=u
                while v<len(x) and x[v]:v+=1
                if v-u>c-b:b,c=u,v
                u=v
            else:u+=1
        d=int(round((T-L)*sr))
        if d<0:
            d=-min(-d,max(0,(c-b)-int(.02*sr)))
            if d>-int(.015*sr):continue
            m=i*n+(b+c)//2;E.append((m+d//2,m+d//2-d,0))     # drop zeros around the middle
        elif d>int(.015*sr):
            m=i*n+((b+c)//2 if c-b>int(.02*sr) else int(np.argmin(r[i:j]))*n+n//2);E.append((m,m,d))
        else:continue
        log.append((p,round(L,2),round(L+d/sr,2)))
    out=[];z=0
    for x,y,d in sorted(E):
        if x<z:continue
        out+=[a[z:x],np.zeros(d,np.int16)];z=y
    out.append(a[z:]);return np.concatenate(out).astype(np.int16),log

# --- one loudness for every new voice, and no mouth clicks in the pauses (owner request 2026-12-30) ---
def declick(a,sr):
    """a click = 60 ms or shorter, alone in a pause: 100 ms+ of quiet before it and 90 ms+ after it (or the end of the recording).
    Bursts nearer to a word are left: they are consonants (პ, ქ, ტ) or their release."""
    n=int(sr*.005);N=len(a)//n
    if N<60:return a,0
    r=np.sqrt((a[:N*n].astype(np.float32).reshape(-1,n)**2).mean(1))+.01;d=20*np.log10(r/np.percentile(r,90));I=[];i=0;a=a.copy();c=0
    while i<N:
        if d[i]>-50:
            j=i
            while j<N and d[j]>-50:j+=1
            I.append((i,j));i=j
        else:i+=1
    for k in range(1,len(I)):
        i,j=I[k];b=i-I[k-1][1];e=I[k+1][0]-j if k+1<len(I) else 999
        if j-i<=12 and b>=20 and e>=18:a[max(0,i-3)*n:min(N,j+3)*n]=0;c+=1
    return a,c
def loudness(x,sr):
    """integrated loudness (ITU-R BS.1770, mono) of float audio -1..1"""
    f=np.fft.rfftfreq(len(x),1/sr);z=np.exp(-2j*np.pi*f/48000)          # the 48 kHz filter pair of the standard, applied by its size only
    H=np.abs((1.53512485958697-2.69169618940638*z+1.19839281085285*z*z)/(1-1.69065929318241*z+.73248077421585*z*z)*(1-2*z+z*z)/(1-1.99004745483398*z+.99007225036621*z*z))
    y=np.fft.irfft(np.fft.rfft(x)*H,len(x));h=int(sr*.1);M=len(y)//h
    if M<4:return None
    p=(y[:M*h].reshape(-1,h)**2).mean(1);p=(p[:-3]+p[1:-2]+p[2:-1]+p[3:])/4;L=lambda v:-.691+10*np.log10(v+1e-12);g=p[L(p)>-70]
    if not len(g):return None
    g=g[L(g)>L(g.mean())-10];return float(L(g.mean()))
def level(a,sr,target=-16.5,peak=.89):
    """same loudness for every recording: one gain for the whole of it, and a soft peak limiter. Tone, pitch and pauses stay."""
    x=a.astype(np.float64)/32768;L=loudness(x,sr)
    if L is None or not -45<L<0:return a,None
    g=float(np.clip(target-L,-9,12));y=x*10**(g/20);n=int(sr*.004);e=np.abs(y);m=np.pad(e,n,'edge')
    w=np.lib.stride_tricks.sliding_window_view(m,2*n+1).max(1);k=np.minimum(1,peak/np.maximum(w,1e-6));h=np.hanning(2*n+3)[1:-1];k=np.convolve(np.pad(k,n,'edge'),h/h.sum(),'valid')
    return (np.clip(y*k,-.98,.98)*32767).astype(np.int16),round(g,1)
