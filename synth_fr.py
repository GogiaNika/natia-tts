import re,hashlib
ABBR=[(r'(\d+)\s*km/h',r'\1 kilomètres par heure',re.I),(r'km/h','kilomètres par heure',re.I),(r'(\d+)\s*mg/l',r'\1 milligrammes par litre',re.I),(r'(\d+(?:[,.]\d+)?)\s*g/l',r'\1 grammes par litre',re.I),
(r'(\d+)\s*°\s*C\b',r'\1 degrés Celsius',0),(r'(\d+)\s*/\s*(\d+)\s*°',r'\1 sur \2',0),(r'(\d+)\s*°',r'\1 degrés',0),(r'(\d+)\s*%',r'\1 pour cent',0),(r'%',' pour cent',0),
(r'(\d+)\s*km\b',r'\1 kilomètres',re.I),(r'(\d+)\s*cm\b',r'\1 centimètres',re.I),(r'(\d+)\s*m\b',r'\1 mètres',0),(r'(\d+)\s*(?:mn|min)\b',r'\1 minutes',re.I),(r'(\d+)\s*h\b',r'\1 heures',0),(r'(\d+)\s*t\b',r'\1 tonnes',0),
(r'\bCO2\b','C O deux',0),(r'(\d+(?:[,.]\d+)?)\s*kg\b',r'\1 kilogrammes',re.I),(r'(\d+(?:[,.]\d+)?)\s*[lL]\b',r'\1 litres',0),(r'\bABS\b','A B S',0),(r'\bESP\b','E S P',0),(r'\bPTAC\b','P T A C',0),(r'\bZFE\b','Z F E',0),(r'\bn°\s*(\d+)',r'numéro \1',re.I),(r'\bn°','numéro',re.I),
(r'\s*×\s*',' multipliée par ',0),(r'\bOUI\b','oui',0),(r'\bNON\b','non',0),(r'\s*:\s*$','.',0),(r'\s*:\s*',', ',0),(r'\s+',' ',0)]
ORD={1:'premier',2:'deuxième',3:'troisième',4:'quatrième',5:'cinquième',6:'sixième',7:'septième',8:'huitième',9:'neuvième',10:'dixième'}
def _ord(m):
    n=int(m.group(1));suf=m.group(2).lower()
    if n==1:return 'première' if suf in ('re','ère','ere') else 'premier'
    if n==2 and suf in ('de','nde'):return 'seconde'
    if n==2 and suf=='nd':return 'second'
    if n in ORD:return ORD[n]
    return '%dième'%n
PRE=[(r'(\d+)\s*/\s*(\d+)(?:e|ème|eme)?(?![\d°\w])',r'\1 sur \2',0),(r'tours\s*/\s*min(?:ute)?s?\b','tours par minute',re.I),
(r'(\d)\s*cl\b',r'\1 centilitres',re.I),(r'(\d)\s*ml\b',r'\1 millilitres',re.I),(r'(\d)\s*s\b(?![\'’\w])',r'\1 secondes',0),
(r'(\d)\s*€',r'\1 euros',0),(r'€',' euros',0),(r'\s*\+\s*',' plus ',0),(r'…',', ',0),(r'\bAFIL\b','a fil',0),
(r'\b(SMS|GPS|AAC|BEA|ABR|PLS|CEPC|GPL|AFU|PV|VTC|PTRA|SUV|TVA|CE|UE|PMR|VL|PL)\b',lambda m:' '.join(m.group(1)),0)]
WORDAC={'VRAI','FAUX','ISOFIX','STOP','TAXI','BUS','PARKING','SAMU','SMUR','AFIL','OTAN','UNESCO','AdBlue','OUI','NON','SOS','OK'}
SPELL=' '.join
PRE2=[(r'(\d+)\s*h\s*(\d{1,2})\b(?!\s*(?:min|mn))',r'\1 heures \2',0),
(r'\bkm\s*²','kilomètres carrés',0),(r'(\d)\s*m²',r'\1 mètres carrés',0),(r'(\d)\s*m³',r'\1 mètres cubes',0),(r'(\d)\s*cm³',r'\1 centimètres cubes',0),(r'‰',' pour mille',0),
(r'l\s*/\s*100\s*km','litres aux cent kilomètres',re.I),(r'g\s*/\s*km','grammes par kilomètre',re.I),(r'\bm\s*/\s*s\b','mètres par seconde',0),(r'\bkm\s*/\s*l\b','kilomètres par litre',re.I),(r'\b(?:tr|t)\s*/\s*min\b','tours par minute',re.I),
(r'(\d)\s*kWh\b',r'\1 kilowattheures',re.I),(r'(\d)\s*kW\b',r'\1 kilowatts',re.I),(r'(\d)\s*dB\b',r'\1 décibels',re.I),(r'(\d)\s*Hz\b',r'\1 hertz',re.I),(r'(\d)\s*mm\b',r'\1 millimètres',re.I),(r'(\d)\s*dl\b',r'\1 décilitres',re.I),(r'(\d)\s*hl\b',r'\1 hectolitres',re.I),(r'(\d)\s*mg\b(?!\s*/)',r'\1 milligrammes',re.I),(r'(\d)\s*g\b(?!\s*/)',r'\1 grammes',0),(r'(\d)\s*(?:CV|cv)\b',r'\1 chevaux',0),(r'(\d)\s*bars?\b',r'\1 bars',re.I),(r'(\d)\s*V\b',r'\1 volts',0),(r'(\d)\s*W\b',r'\1 watts',0),(r'(\d)\s*A\b(?![a-zé])',r'\1 ampères',0),(r'(\d)\s*ha\b',r'\1 hectares',0),(r'(\d)\s*(?:jrs?|j)\b',r'\1 jours',0),(r'(\d)\s*sec\b',r'\1 secondes',re.I),
(r'(?<![\w\-\'’])(e)st(?=\s+(?:de|d[\'’])\b)',lambda m:'è' if m.group(1)=='e' else 'È',0),(r'\betc\.','et cetera',re.I),(r'\bc\.-à-d\.','c\'est-à-dire',re.I),(r'\bcf\.','voir',re.I),(r'\bex\.','par exemple',re.I),(r'\benv\.','environ',re.I),(r'\bmax\.','maximum',re.I),(r'\bapprox\.','approximativement',re.I),(r'\bqqch\b','quelque chose',re.I),(r'\bqqn\b','quelqu\'un',re.I),(r'\bM\.(?=\s)','monsieur',0),(r'\bMme\b','madame',0),(r'\bMlle\b','mademoiselle',0),(r'\bDr\.?(?=\s)','docteur',0),(r'\bMgr\b','monseigneur',0),(r'\bart\.(?=\s)','article',re.I),(r'\bn°','numéro',re.I),(r'\bN°\s*','numéro ',0),(r'\bvs\b','contre',0),(r'\s*&\s*',' et ',0),(r'\s*=\s*',' égale ',0),(r'\s*≥\s*',' supérieur ou égal à ',0),(r'\s*≤\s*',' inférieur ou égal à ',0),(r'\s*>\s*',' supérieur à ',0),(r'\s*<\s*',' inférieur à ',0),(r'\b4\s*[x×]\s*4\b','quatre quatre',0),
(r'\b(PTAC|PTRA|PTC|PV|VL|PL|VTC|VUL|TC|ABS|ESP|ASR|AFU|ZFE|ADAS|GPS|BEA|CEPC|PLS|GPL|GNV|SMS|AAC|BSR|ETM|CSR|FIMO|FCO|ONISR|DDT|ANTS|ASSR|APER|SIV|VIN|CNI|CT|FAP|EGR|LED|USB|TV|DVD|GSM|PMR|SUV|TVA|CE|UE|ABR|CRS|RN|RD|EDC|VHR|VE|HC|CO|TPMS)\b',lambda m:' '.join(m.group(1)),0),
(r'\bCO2\b','C O deux',0),(r'\b([A-Z])(\d{1,3})\b',r'\1 \2',0),(r'\b(SP|RN|RD|DN)\s*(\d+)',lambda m:' '.join(m.group(1))+' '+m.group(2),0)]
SING=r'(heures|minutes|secondes|mètres|kilomètres|centimètres|millimètres|litres|kilogrammes|grammes|tonnes|euros|centilitres|millilitres|kilowatts|décibels|jours|ampères|volts|watts|hectares)'
def _generic_caps(x):
    def f(m):
        w=m.group(0)
        if w in WORDAC or re.fullmatch(r'[IVXLCDM]+',w) or len(w)<2 or len(w)>6:return w
        return ' '.join(w)
    return re.sub(r'\b[A-Z]{2,6}\b',f,x)
def norm(s):
    x=str(s)
    x=re.sub(r'\((?:s|nt|ent|e|es|x|aux|ne)\)','',x)
    x=re.sub(r'(\d)m(\d{2})\b',r'\1 mètres \2',x)
    if x==x.upper() and len(re.findall(r'[A-ZÉÈÀ]{2,}',x))>=3: x=x.lower()
    x=x.replace('NOx','oxydes d\'azote')
    for r,v,f in PRE: x=re.sub(r,v,x,flags=f)
    for r,v,f in PRE2: x=re.sub(r,v,x,flags=f)
    x=re.sub(r'(?<=[A-Za-zéèêàùçôîïâëû]{4})/(?=[A-Za-zéèêàùçôîïâëû]{4})',' ou ',x)
    x=re.sub(r'\s+/\s+',', ',x)
    x=re.sub(r'\b(\d+)(ère|ere|re|er|ers|nde|nd|de|ème|eme|e)\b',_ord,x,flags=re.I)
    for r,v,f in ABBR: x=re.sub(r,v,x,flags=f)
    x=re.sub(r'\b([01])\s+'+SING+r'\b',lambda m:m.group(1)+' '+m.group(2)[:-1],x)
    x=_generic_caps(x)
    return x.strip()
def hid(t): return hashlib.sha1(t.encode()).hexdigest()[:12]

def parts_of(q):
    items=[]
    if q.get('fr'): items.append(('q',q['fr']))
    for g in q.get('g',[]):
        if g.get('sub'): items.append(('s',g['sub'][0]))
        for o in g.get('o',[]): items.append(('o','Réponse '+o[0]+', '+o[1]))
    return items
def fin(t):
    n=norm(t);return n if n.endswith(('.','?','!')) else n+'.'


# elision before spelled-out acronyms: "L'A B S" -> "La B S" (apostrophe must not be read)
_norm_before_elis=norm
def norm(t):
    s=_norm_before_elis(t)
    s=re.sub(r"\b([LlDdJj])['’]([AIOU])(?= [A-Z]\b)",lambda m:m.group(1)+m.group(2).lower(),s)
    s=re.sub(r"\b([LlDdJj])['’]E(?= [A-Z]\b)",lambda m:m.group(1)+"e E",s)
    return s
