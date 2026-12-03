import re,hashlib
ABBR=[(r'(\d+)\s*km/h',r'\1 kilomètres par heure',re.I),(r'km/h','kilomètres par heure',re.I),(r'(\d+)\s*mg/l',r'\1 milligrammes par litre',re.I),(r'(\d+(?:[,.]\d+)?)\s*g/l',r'\1 grammes par litre',re.I),
(r'(\d+)\s*/\s*(\d+)\s*°',r'\1 sur \2',0),(r'(\d+)\s*°',r'\1 degrés',0),(r'(\d+)\s*%',r'\1 pour cent',0),(r'%',' pour cent',0),
(r'(\d+)\s*km\b',r'\1 kilomètres',re.I),(r'(\d+)\s*cm\b',r'\1 centimètres',re.I),(r'(\d+)\s*m\b',r'\1 mètres',0),(r'(\d+)\s*(?:mn|min)\b',r'\1 minutes',re.I),(r'(\d+)\s*h\b',r'\1 heures',0),(r'(\d+)\s*t\b',r'\1 tonnes',0),
(r'\bCO2\b','C O deux',0),(r'\bn°\s*(\d+)',r'numéro \1',re.I),(r'\bn°','numéro',re.I),(r'\b1ère\b','première',re.I),(r'\b1er\b','premier',re.I),(r'\b2ème\b','deuxième',re.I),(r'\b(\d+)ème\b',r'\1ième',re.I),
(r'\s*×\s*',' multipliée par ',0),(r'\bOUI\b','oui',0),(r'\bNON\b','non',0),(r'\s*:\s*$','.',0),(r'\s*:\s*',', ',0),(r'\s+',' ',0)]
def norm(s):
    x=str(s)
    for r,v,f in ABBR: x=re.sub(r,v,x,flags=f)
    if x==x.upper() and re.search(r'[A-ZÉÈÀ]{4,}',x): x=x.lower()
    return x.strip()
def hid(t): return hashlib.sha1(t.encode()).hexdigest()[:12]

def parts_of(q):
    items=[]
    if q.get('fr'): items.append(('q',q['fr']))
    for g in q.get('g',[]):
        if g.get('sub'): items.append(('s',g['sub'][0]))
        for o in g.get('o',[]): items.append(('a','Réponse '+o[0]));items.append(('o',o[1]))
    return items
def fin(t):
    n=norm(t);return n if n.endswith(('.','?','!')) else n+'.'
