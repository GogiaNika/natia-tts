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
PRE=[(r'(\d+)\s*/\s*(\d+)\s*(?:e|ème|eme)?(?![\d°])',r'\1 sur \2',0),(r'tours\s*/\s*min(?:ute)?s?\b','tours par minute',re.I),
(r'(\d)\s*cl\b',r'\1 centilitres',re.I),(r'(\d)\s*ml\b',r'\1 millilitres',re.I),(r'(\d)\s*s\b(?![\'’\w])',r'\1 secondes',0),
(r'(\d)\s*€',r'\1 euros',0),(r'€',' euros',0),(r'\s*\+\s*',' plus ',0),(r'…',', ',0),(r'\bAFIL\b','a fil',0),
(r'\b(SMS|GPS|AAC|BEA|ABR|PLS|CEPC|GPL|AFU|PV|VTC|PTRA|SUV|TVA|CE|UE|PMR|VL|PL)\b',lambda m:' '.join(m.group(1)),0)]
def norm(s):
    x=str(s)
    for r,v,f in PRE: x=re.sub(r,v,x,flags=f)
    x=re.sub(r'\b(\d+)(ère|ere|re|er|ers|nde|nd|de|ème|eme|e)\b',_ord,x,flags=re.I)
    for r,v,f in ABBR: x=re.sub(r,v,x,flags=f)
    if x==x.upper() and re.search(r'[A-ZÉÈÀ]{4,}',x): x=x.lower()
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
