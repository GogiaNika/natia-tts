# "🧹" in the owner's voice editor (2027-01-01): finds clicks and breaths by itself and silences them. Nothing is generated, no word is touched.
# W = words with their place from the editor: [start, end, first letters, last letters]. Without W (or next to a consonant that is a click or noise itself) the place is only reported.
import numpy as np
SR=22050;H=110;T=H/SR            # one step = 5 ms
VOW='აეიოუaeiouyàâéèêëîïôùûœ';SON='ნმლრვnmlrv';NOISY='სშხჩცწჭფთქპტკყჰsxzjcçfptkqhbdg'
def _feat(x):
    n=len(x)//H;db=20*np.log10(np.sqrt((x[:n*H].reshape(-1,H)**2).mean(1))+1e-6)
    d=x[:len(x)//3*3].reshape(-1,3).mean(1);fs=SR/3;h=H/3;w=int(fs*.03);l0=int(fs/420);l1=int(fs/75);v=np.zeros(n)
    for f in np.flatnonzero(db>-62):
        s=int(f*h+h/2)-w//2
        if s<0 or s+w+l1>=len(d):continue
        a=d[s:s+w];c=np.correlate(d[s:s+w+l1],a,'valid')[l0:];cs=np.concatenate([[0],np.cumsum(d[s:s+w+l1]**2)]);e=(cs[w:]-cs[:-w])[l0:];v[f]=(c/np.sqrt(e*(a@a)+1e-12)).max()
    return db,v,n
def _glued(x,db,v,ref,n):
    """breath that follows a hissing consonant without a pause (31·20 „გამაფრთხილებს, თუ“): long, never voiced, duller than ს and separated from it by a dip"""
    N=512;w=np.hanning(N);f=np.fft.rfftfreq(N,1/SR);hi=f>4200;q=np.ones(n);R=[]
    for i in np.flatnonzero((v<.62)&(db>ref-48)&(db<ref-13)):
        a=i*H+H//2-N//2
        if a<0 or a+N>len(x):continue
        p=np.abs(np.fft.rfft(x[a:a+N]*w))**2;q[i]=p[hi].sum()/(p[f>300].sum()+1e-15)
    ok=(q<.42)&(v<.62)&(db>ref-48)&(db<ref-13);i=0
    while i<n:
        if not ok[i]:i+=1;continue
        j=i
        while j<n and (ok[j] or ok[j:j+3].sum()>=2):j+=1
        if j-i>=28:R.append((i,j))      # 140 ms: no consonant is that long
        i=j
    return R
def find(x,W=None):
    """-> list of dict(a,b seconds, t 'click'|'air', sure bool)"""
    db,v,n=_feat(x);ref=np.percentile(db,92);th=max(-66,ref-56);on=db>th;I=[];i=0;R=[]
    while i<n:
        if not on[i]:i+=1;continue
        j=i
        while j<n and (on[j] or on[j:j+3].any()):j+=1
        I.append([i,j]);i=j
    vo=(v>.68)&(db>ref-30);SP=[]
    for i,j in I:
        if vo[i:j].sum()>=8 or j-i>=90 or db[i:j].max()>ref-9:SP.append((i,j))     # speech
    if not SP:return []
    W=[(float(a),float(b),str(f)[:3],str(l)[-3:]) for a,b,f,l in (W or [])]
    def nxt(t):      # the word that starts at this sound
        k=min(W,key=lambda w:abs(w[0]-t),default=None);return k if k and abs(k[0]-t)<.1 else None
    def prv(t):
        k=min(W,key=lambda w:abs(w[1]-t),default=None);return k if k and abs(k[1]-t)<.2 else None
    def head(w):return bool(w) and w[2][:1] in tuple(VOW+SON) and not any(c in NOISY for c in w[2])
    def tail(w):return bool(w) and w[3][-1:] in tuple(VOW+SON) and not any(c in NOISY for c in w[3][-2:])
    def closing(q):      # the word starts with a soft hum (ბ დ გ before they open): a click before the hum is not their release
        s=x[(q+2)*H:(q+8)*H]
        if len(s)<300:return False
        p=np.abs(np.fft.rfft(s*np.hanning(len(s))))**2;f=np.fft.rfftfreq(len(s),1/SR);return p[f>900].sum()<.01*p.sum()
    def own(q):          # the word has its own sharp release at its very start, after real quiet: whatever ticks before it is not part of it
        return q>=7 and q+2<n and db[q-6:q-1].max()<ref-44 and db[q:q+2].max()>ref-26 and v[q:q+2].max()<.35
    add=lambda i,j,t,s:R.append(dict(a=round(i*T,3),b=round(j*T,3),t=t,sure=bool(s),db=round(float(db[i:j].max()-ref),1)))
    for i,j in I:
        if (i,j) in SP:continue
        p=max((e for s,e in SP if e<=i),default=None);q=min((s for s,e in SP if s>=j),default=None);L=j-i;t='click' if L<=12 else 'air'
        if db[i:j].max()<ref-50:continue
        ok=True
        if q is not None and q-j<(20 if L<=12 else 12):w=nxt(q*T);ok=bool(w) and (head(w) or w[2][:1] in tuple(VOW) and t=='click' or L<=8 and q-j>=3 and w[2][:1] in tuple('ბდგზძჯ') and closing(q) or L<=8 and q-j>=5 and (own(q) or own(q+1) or own(q+2)))
        if p is not None and i-p<(40 if L<=12 else 30):w=prv(p*T);ok=ok and tail(w)
        add(i,j,t,ok and L<=160)
    for i,j in SP:
        V=np.flatnonzero(vo[i:j])
        if len(V)<8:continue
        # weak ticks just before the word, too near to stand alone
        q=next((f for f in range(i,min(i+40,j-6)) if (db[f:f+6]>ref-24).sum()>=5),None)
        if q is not None and q-i>=7 and db[i:q-3].max()<ref-25 and np.median(db[i:q-3])<ref-44 and np.median(v[i:q-3])<.5:
            w=nxt(q*T) or nxt(i*T);add(i,q-3,'click',head(w) or own(q) or own(q-1) or own(q+1))
        # air before the first voiced sound of a word that begins with a vowel or ნ მ ლ რ ვ
        k=i+V[0]
        if k-i>=16 and np.median(v[i:k])<.55:
            w=nxt(i*T) or nxt(k*T);e=k-4
            add(i,e,'air',head(w) and db[i:e].max()<ref-14)
        # air that goes on after the last voiced sound
        k=i+V[-1]+1
        if j-k>=18 and np.median(v[k+4:j])<.5:
            w=prv(k*T) or prv(j*T);s=k+5
            while s<j and db[s:j].max()>ref-32:s+=1          # the vowel itself dies away first
            if j-s>=10 and tail(w):add(s,j,'air',True)
    for i,j in _glued(x,db,v,ref,n):
        m=(i+j)/2*T;w=min((q for q in W if q[0]<i*T-.05),key=lambda q:abs(q[1]-i*T),default=None)      # only after a word that ends in ს ც წ ზ: ხ and შ are long by nature
        if not w or abs(w[1]-m)>.3 or w[3][-1:] not in tuple('სცწზ') or any(q[0]+.05<m<q[1]-.16 for q in W):continue
        if not any(r['a']<j*T and r['b']>i*T for r in R):R.append(dict(a=round(i*T,3),b=round(j*T,3),t='air',sure=False,db=round(float(db[i:j].max()-ref),1),g=1))
    # loud pieces are consonants, not noise: do not bother the owner with them
    return sorted([r for r in R if r['sure'] or r.get('g') or -46<r['db']<-20 and r['b']-r['a']<.3],key=lambda r:r['a'])
def clean(x,W=None,flip=()):
    """silences what is sure; flip = numbers the owner switched by hand"""
    F=find(x,W);g=np.ones(len(x));n=len(x)
    for k,r in enumerate(F):
        r['off']=bool(r['sure'])!=(k in flip)
        if not r['off']:continue
        e=.01 if r['t']=='click' else .004;u=max(0,int((r['a']-e)*SR));z=min(n,int((r['b']+e)*SR));w=min(int(.005*SR),(z-u)//3);q=w if r['t']=='click' else max(w,min(int(.03*SR),(z-u)//2));m=np.zeros(z-u);m[:q]=np.linspace(1,0,q);m[-w:]=np.linspace(0,1,w);g[u:z]=np.minimum(g[u:z],m)
    return x*g,F
