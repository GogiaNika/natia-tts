import json,glob,re,hashlib,subprocess,os
from concurrent.futures import ThreadPoolExecutor
ORD={'A':'პასუხი ერთი','B':'პასუხი ორი','C':'პასუხი სამი','D':'პასუხი ოთხი','E':'პასუხი ხუთი','F':'პასუხი ექვსი'}
LAT={'Stop and Start':'სტოპ ენდ სტარტ','ABS':'ა-ბე-ეს','ESP':'ე-ეს-პე','AFU':'ა-ეფ-უ','AFIL':'აფილ','ABR':'ა-ბე-ერ','GPS':'ჯი-პი-ეს','SMS':'ეს-ემ-ეს','LED':'ლედ','PTAC':'პე-ტაკ','PLS':'პე-ელ-ეს','CEPC':'სე-ე-პე-სე','BEA':'ბე-ე-ა','AAC':'ა-ა-სე','SAMU':'სამუ','ZFE':'ზედ-ეფ-ე','eCall':'ი-ქოლ','STOP':'სტოპ','CO₂':'ნახშირორჟანგ','max':'მაქს','ISOFIX':'იზოფიქს','SOS':'ეს-ო-ეს','e-constat':'ე-კონსტა','Crit’Air':'კრიტ-ერ','Crit\'Air':'კრიტ-ერ'}
LAT2={'ADAS':'ა-დე-ა-ეს','AEB':'ა-ე-ბე','ACC':'ა-სე-სე','FAP':'ეფ-ა-პე','EGR':'ე-ჟე-ერ','TPMS':'ტე-პე-ემ-ეს','USB':'უ-ეს-ბე','OBD':'ო-ბე-დე','ECU':'ე-სე-უ','ESC':'ე-ეს-სე','ASR':'ა-ეს-ერ','ACP':'ა-სე-პე','VIN':'ვე-ი-ენ',
'EBD':'ე-ბე-დე','TCS':'ტე-სე-ეს','DSC':'დე-ეს-სე','LDW':'ელ-დე-დუბლვე','LKA':'ელ-კა-ა','BSD':'ბე-ეს-დე','HUD':'ჰუდ','HID':'აშ-ი-დე','PV':'პე-ვე','CT':'სე-ტე','ETG':'ე-ტე-ჟე','CPF':'სე-პე-ეფ','CRS':'სე-ერ-ეს','SMUR':'სმური','SDIS':'ეს-დე-ი-ეს','ANTS':'ა-ენ-ტე-ეს','ASP':'ა-ეს-პე','PTRA':'პე-ტე-ერ-ა','PTR':'პე-ტე-ერ','VL':'ვე-ელ','PL':'პე-ელ','VP':'ვე-პე','VU':'ვე-უ','RN':'ერ-ენ','RD':'ერ-დე','ZFEm':'ზედ-ეფ-ე-ემ','ZAPA':'ზაპა','PPA':'პე-პე-ა','BSR':'ბე-ეს-ერ','ASSR':'ა-ეს-ეს-ერ','AM':'ა-ემ','GPL':'ჟე-პე-ელ','GNV':'ჟე-ენ-ვე','GNL':'ჟე-ენ-ელ','SP95':'ეს-პე ოთხმოცდათხუთმეტი','SP98':'ეს-პე ოთხმოცდათვრამეტი','E10':'ე ათი','E85':'ე ოთხმოცდახუთი','NOx':'ენ-ო-იქს','NOX':'ენ-ო-იქს','SUV':'ეს-იუ-ვი','SIM':'სიმ','PIN':'პინ','QR':'კიუ-არ','Wi-Fi':'ვაი-ფაი','WiFi':'ვაი-ფაი','Bluetooth':'ბლუთუზ','airbag':'ეარბეგი','Airbag':'ეარბეგი','AIRBAG':'ეარბეგი','VTC':'ვე-ტე-სე','SOS':'ეს-ო-ეს','ADN':'ა-დე-ენ','TVA':'ტე-ვე-ა','CMU':'სე-ემ-უ','DOM':'დომ','TOM':'ტომ'}
LET={'A':'ა','B':'ბე','C':'ცე','D':'დე','N':'ენ','P':'პე','R':'ერ','a':'ა','b':'ბე','c':'ცე'}
ORDN={'1':'პირველ','2':'მეორე','3':'მესამე','4':'მეოთხე','5':'მეხუთე','6':'მეექვსე'}
TEN={'1':'ერთი','2':'ორი','3':'სამი','5':'ხუთი','8':'რვა','10':'ათი'}
def _unit(stem):
    def f(m):
        n,suf=m.group(1),m.group(2) or ''
        if not suf:return f'{n} {stem}ი'
        if suf=='დან':return f'{n} {stem}იდან'
        if suf=='მდე':return f'{n} {stem}ამდე'
        if suf in('ით','ის','ია','იან'):return f'{n} {stem}{suf}'
        return f'{n} {stem}{suf}'
    return f
def _kmh(m):
    n,suf=m.group(1),m.group(2) or ''
    t={'':'კილომეტრი საათში','ით':'კილომეტრი საათში სიჩქარით','ზე':'კილომეტრ საათზე','მდე':'კილომეტრ საათამდე','მდეა':'კილომეტრ საათამდეა','დან':'კილომეტრ საათიდან','ის':'კილომეტრ საათის','ია':'კილომეტრი საათშია'}.get(suf,'კილომეტრი საათში '+suf)
    if suf in('ზე','მდე','მდეა') and n.isdigit():n=kastem(n)
    return f'{n} {t}'.strip()
def _ton(m):
    n,suf=m.group(1),m.group(2) or ''
    w={'':'ტონა','ის':'ტონის','ით':'ტონით','დან':'ტონიდან','მდე':'ტონამდე','ია':'ტონაა'}.get(suf,'ტონა'+suf)
    return f'{n} {w}'
def _pct(m):
    n,suf=m.group(1),m.group(2) or ''
    return f'{n} პროცენტ'+({'':'ი','დან':'იდან','მდე':'ამდე'}.get(suf,suf))

_U=['ნული','ერთი','ორი','სამი','ოთხი','ხუთი','ექვსი','შვიდი','რვა','ცხრა','ათი','თერთმეტი','თორმეტი','ცამეტი','თოთხმეტი','თხუთმეტი','თექვსმეტი','ჩვიდმეტი','თვრამეტი','ცხრამეტი']
_T={20:'ოც',40:'ორმოც',60:'სამოც',80:'ოთხმოც'}
_H=['','ას','ორას','სამას','ოთხას','ხუთას','ექვსას','შვიდას','რვაას','ცხრაას']
def kanum(n):
    n=int(n)
    if n<20:return _U[n]
    if n<100:
        b=n//20*20;r=n%20
        return _T[b]+('და'+_U[r] if r else 'ი')
    if n<1000:
        h,r=divmod(n,100)
        return _H[h]+(' '+kanum(r) if r else 'ი')
    if n<1000000:
        t,r=divmod(n,1000)
        pre='' if t==1 else kanum(t)+' '
        return pre+('ათას '+kanum(r) if r else 'ათასი')
    return ' '.join(_U[int(c)] for c in str(n))
def kastem(n):
    w=kanum(n);return w[:-1] if w.endswith('ი') else w
def kaord(n):
    n=int(n)
    if n==1:return 'პირველი'
    w=kastem(n)
    if n==2:w='ორ'
    return 'მე'+w+'ე'
def _nextnoun(rest):
    ws=re.findall(r'[ა-ჰ]+',rest[:60])
    if len(ws)>1 and ws[0].endswith('ო'):return ws[1]
    return ws[0]
def _trunc(w):
    # numeral before a noun: drop the final -ი for dative (-ს) and dative/adverbial-based postpositions; keep it for genitive (-ის), instrumental (-ით), -დან, nominative
    w=re.sub(r'(ა|ც|ც)$','',w) if re.search(r'(შია|ზეა|მდეა|თანაა|შიც|ზეც|საც)$',w) else w
    if re.search(r'(ის|ით|დან|ისთვის|ითაა|ისაა|დანაა)$',w):return False
    return bool(re.search(r'(ში|ზე|თან|მდე|ად|ს|ლიტრ|მეტრ)$',w))   # "25 სანტილიტრ ლუდში"
def numwords(x):
    x=re.sub(r'(\d+)\.(\d+)',lambda m:kanum(m.group(1))+' წერტილი '+kanum(m.group(2)),x)
    x=re.sub(r'(\d+)-ე(?![ა-ჰ])',lambda m:kaord(m.group(1)),x)
    x=re.sub(r'(\d+)-([ა-ჰ]+)',lambda m:(kanum(m.group(1)) if re.match(r'დან',m.group(2)) and kanum(m.group(1)).endswith('ი') else kastem(m.group(1)))+m.group(2),x)
    x=re.sub(r'\d+(?= ([ა-ჰ]+))',lambda m:(kastem(m.group(0)) if _trunc(_nextnoun(x[m.end():])) and kanum(m.group(0)).endswith('ი') else kanum(m.group(0))),x)
    x=re.sub(r'\d+',lambda m:kanum(m.group(0)),x)
    return x
def norm(s):
    x=str(s)
    x=re.sub(r'\s*\([^)]*[A-Za-zÀ-ÿ][^)]*\)','',x)
    x=re.sub(r'\s*\(ცეპლენის\)','',x)
    x=re.sub(r'^\s*[–-]\s*','',x)
    x=re.sub(r'(\d+)\s*°C',r'\1 გრადუსი',x)
    for k,v in LAT.items():x=x.replace(k,v)
    for k,v in LAT2.items():x=re.sub(r'(?<![A-Za-z])'+k+r'(?![A-Za-z])',v,x)
    x=re.sub(r'(?<![A-Za-z])([ABCDNPR])-(ზე|ში|ს|სა|თან|დან|მდე|ით|ად)(?![ა-ჰ])',lambda m:LET[m.group(1)]+m.group(2),x)
    x=re.sub(r'(?<![A-Za-z])([ABCDNPRabc])(?![A-Za-z])',lambda m:LET[m.group(1)],x)
    x=re.sub(r'(?<![ა-ჰ])([აბცდ])\)',lambda m:{'ა':'ა','ბ':'ბე','ც':'ცე','დ':'დე'}[m.group(1)],x)
    x=x.replace('„01“','„ნულ ერთი“').replace('"01"','„ნულ ერთი“')
    x=x.replace('№','ნომერი ')
    x=re.sub(r'(\d) (\d{3})(?!\d)',r'\1\2',x)
    x=re.sub(r'მე-([1-6])(?!\d)',lambda m:ORDN[m.group(1)] if m.group(1)!='1' else 'პირველ',x)
    x=re.sub(r'\b(10|[12358])/10\b',lambda m:TEN[m.group(1)]+' მეათედი',x)
    x=re.sub(r'(\d+)\s*[–-]\s*(\d+)',r'\1-დან \2',x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*კმ/სთ(?:-(\w+))?',_kmh,x);x=re.sub(r'სიჩქარით(\s+სიჩქარით)+','სიჩქარით',x);x=x.replace('კმ/სთ','კილომეტრი საათში')
    x=re.sub(r'მგ/ლ(?:-(\w+))?','მილიგრამი ლიტრზე',x);x=re.sub(r'გ/ლ(?:-(\w+))?','გრამი ლიტრზე',x)
    x=re.sub(r'(\d+)\s*%(?:-(\w+))?',_pct,x)
    x=re.sub(r'(\d+)\s*°C',r'\1 გრადუსი',x);x=re.sub(r'(\d+)\s*°(?:-(\w+))?',_unit('გრადუს'),x)
    x=re.sub(r'(\d+)\s*სმ³',r'\1 კუბური სანტიმეტრი',x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*კმ(?:-(\w+))?(?![ა-ჰ])',_unit('კილომეტრ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*მმ(?:-(\w+))?(?![ა-ჰ])',_unit('მილიმეტრ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*სმ(?:-(\w+))?(?![ა-ჰ])',_unit('სანტიმეტრ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*სლ(?:-(\w+))?(?![ა-ჰ])',_unit('სანტილიტრ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*km/h()',_kmh,x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*km(?:-(\w+))?(?![A-Za-z/])',_unit('კილომეტრ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*cm(?:-(\w+))?(?![A-Za-z])',_unit('სანტიმეტრ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*mm(?:-(\w+))?(?![A-Za-z])',_unit('მილიმეტრ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*kg(?:-(\w+))?(?![A-Za-z])',_unit('კილოგრამ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*სთ(?:-(\w+))?(?![ა-ჰ])',_unit('საათ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*წთ(?:-(\w+))?(?![ა-ჰ])',_unit('წუთ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*წმ(?:-(\w+))?(?![ა-ჰ])',_unit('წამ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*ტ(?:-(\w+))?(?![ა-ჰ])',_ton,x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*ლ(?:-(\w+))?(?![ა-ჰ])',_unit('ლიტრ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*კგ(?:-(\w+))?(?![ა-ჰ])',_unit('კილოგრამ'),x)
    x=re.sub(r'(\d+(?:,\d+)?)\s*მ(?:-(\w+))?(?![ა-ჰ])',_unit('მეტრ'),x)
    x=re.sub(r'\b1,50?\b','ერთნახევარი',x);x=re.sub(r'\b2,50?\b','ორნახევარი',x)
    x=re.sub(r'(\d+),(\d+)',r'\1 მთელი \2',x)
    x=x.replace(' + ',' პლუს ').replace(' × ',' გამრავლებული ')
    x=numwords(x)
    x=re.sub(r'\s*:\s*$','.',x);x=re.sub(r'\s*:\s*',', ',x);x=re.sub(r'\s+',' ',x)
    return x.strip()
def hid(t):return hashlib.sha1(t.encode()).hexdigest()[:12]
import re as _re
def fin(t):
    n=norm(t).replace('ფიზიკურ','ფიზიიკურ')
    n=_re.sub(r'^((?:პასუხი [ა-ჰ]+, )?)გავდივარ(?=[.:;!?]?$)',r'\1გავდივარრ',n.strip())  # owner choice 2026-12-02: standalone "გავდივარ" -> "გავდივარრ"
    return n if n.endswith(('.','?','!')) else n+'.'
def parts_of(q):
    it=[]
    if q.get('ka'):it.append(('q',q['ka']))
    for g in q['g']:
        if g.get('sub') and g['sub'][1]:it.append(('s',g['sub'][1]))
        for o in g['o']:
            it.append(('o',ORD.get(o[0],o[0])+', '+(o[2] or o[1])))
    return it
