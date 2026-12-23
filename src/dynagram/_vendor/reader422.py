"""Interpret each selected source independently. Only the final reduction sees multiple sources."""
import re
from difflib import SequenceMatcher
from dataclasses import dataclass

CARD='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()
ORD='zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth'.split()
NUMBER={w:str(i) for i,w in enumerate(CARD)}
NUMBER.update({w:str(i)+'#' for i,w in enumerate(ORD)})
IGNORE=set('the an a to it that in of at and with for by are is was as were this have had has would on from into about or he she his her their they there also be been its do does did being which who whose after before later than prior more less over under s film movie actor actress'.split())
UNIT=set('year month day week hour kilometer mile meter percent dollar million billion thousand kilo kilogram gram minute second point vote seat'.split())
OPPOSITES=[('prequel','sequel'),('earlier','later'),('above','below'),('inside','outside'),
 ('north','south'),('east','west'),('up','down'),('open','closed'),('alive','dead'),
 ('win','lose'),('increase','decrease'),('accept','reject'),('male','female'),
 ('approve','reject'),('legal','illegal'),('true','false'),('include','exclude'),
 ('allow','forbid'),('left','right'),('positive','negative'),('before','after'),
 ('higher','lower'),('older','younger'),('more','less'),('married','unmarried')]
ALTS={}
for a,b in OPPOSITES:
    ALTS.setdefault(a,set()).add(b);ALTS.setdefault(b,set()).add(a)
IRREGULAR=dict(won='win',lost='lose',children='child',men='man',women='woman',built='build',birth='born',
                died='death',wrote='write',written='write',made='make',began='begin',begun='begin',
                directed='direct',released='release',founded='found',published='publish',played='play',
                including='include',became='become',stars='star',starred='star',starring='star',
                awarded='award',received='receive',receiving='receive',announced='announce',
                publishes='publish',opened='open',launched='launch',introduced='introduce',
                scored='score',aired='air',established='establish',completed='complete',
                produced='produce',formed='form',married='married',graduated='graduate')
CONDITIONAL=re.compile(r"\b(?:if|unless|might|maybe|could|would|reportedly|allegedly|rumou?red|possibly|planned|plans?|supposed|proposed|approximately|estimated|around|scheduled|expected|nearly|almost|probably|appears?|apparently|suggests?|believes?|claimed|denied|denies|uncertain|unsure)\b",re.I)
NEG={'not','never','no','without','neither','nobody','none','nor'}
DATE_CUES=set('year annual founded born death premiere first debut launch signed air release publish build open start begin finish end marry married retire join form establish introduce win happen occur create'.split())
SPAN={'during','since','until','between','through','another','elsewhere','different','again','later','previous','second','new','former','other','subsequent','previously','separately','additional','each','another','several','various','sometimes','alternatively'}
def root(s):
    if s in NUMBER:return NUMBER[s]
    if s in IRREGULAR:return IRREGULAR[s]
    if s.endswith('ies') and len(s)>4:return s[:-3]+'y'
    if s.endswith('s') and len(s)>4 and not s.endswith(('ss','us','is','ous')):return s[:-1]
    return s
def parse(s):
    title,body='',s.strip()
    m=re.fullmatch(r'\[([^\]\n]+)\]\s+(.+)',body)
    if m:title,body=m.groups()
    body=re.sub(r'-[LR][SR]B-',' ',body,flags=re.I)
    body=re.sub(r"n['’]t\b",' not',body,flags=re.I)
    body=re.sub(r'(?<=\d),(?=\d{3}\b)','',body)
    body=re.sub(r'\b(\d+)(?:st|nd|rd|th)\b',r'\1#',body,flags=re.I)
    tokens=tuple(re.findall(r"\d+(?:\.\d+)?#?|[^\W\d_]+",body.casefold()))
    return title.casefold(),body,tokens
def content(t):return tuple(root(w) for w in t if w not in IGNORE and w not in NEG)
def numeric(w):return w[:1].isdigit()
def form(w):
    if w.endswith('#'):return 'rank'
    return 'year' if len(w)==4 and w.isdigit() and 1000<=int(w)<=2199 else 'count'
def values(t):
    for i,s in enumerate(t):
        w=root(s)
        if not numeric(w):continue
        if w=='1' and (i+1==len(t) or t[i+1] in ('of','who','which','that')):continue
        prev=' '.join(t[max(0,i-3):i])
        op='='
        for k,choices in [('<',('before','prior to','earlier than','less than','under','below','fewer than')),
                          ('>',('after','later than','more than','over','above','greater than')),
                          ('>=',('at least',)),('<=',('at most','by','up to'))]:
            if any((' '+prev).endswith(' '+c) for c in choices):op=k;break
        if prev.split()[-1:] in (['from'],['since'],['until'],['between'],['about']):continue
        if w.endswith('#') and t[i+1:i+2] and t[i+1] in ('of','to','time'):continue
        yield i,form(w),op,float(w.rstrip('#'))
def same_number(x,y,op):
    return {'=':y==x,'<':y<x,'>':y>x,'>=':y>=x,'<=':y<=x}[op]
def near(t,i,n):
    return set(w for w in content(t[max(i-n,0):i]+t[i+1:i+n+1]) if not numeric(w))
def ambiguous(body,t):
    return (CONDITIONAL.search(body) or bool(NEG.intersection(t)) or
            bool({'or','may','except','rather','but'} & set(t)))
def comparable(q,d):
    # Source headings are never evidence by themselves.
    cq,cd=content(q),content(d)
    terms={w for w in cq if not numeric(w)}
    overlap=terms.intersection(cd)
    return len(overlap)>=2 and len(overlap)>=.56*len(terms)
FAMILY=set('sister brother cousin grandfather grandmother partner relative nephew niece father mother wife husband son daughter parents parent aunt uncle twin friend colleague assistant'.split())
MONTH={m:i for i,m in enumerate('january february march april may june july august september october november december'.split(),1)}
def source_terms(q,d):
    """Allow a title to resolve only an explicit local reference."""
    title,body,t=d
    if not title:return t
    name=parse(title)[2]
    core=content(name)
    if not core or not set(core)<=set(content(q[2])) or not t:return t
    if t[0] in ('it','he','she','they') and not set(t[:6])&FAMILY:return name+t[1:]
    if len(core)>1 and t[0]==core[-1] and not set(t[:5])&FAMILY:return name+t[1:]
    if len(core)>1 and core[-1] in t:
        j=t.index(core[-1])
        if 0<j<7 and all(w in MONTH or w in ('on','in','at') or w.isdigit() for w in t[:j]):
            return t[:j]+name+t[j+1:]
    return t
def month(t,i):
    # Accept a directly bound month, optionally separated by a day number or "of".
    if i<1:return 0
    if t[i-1] in MONTH:return MONTH[t[i-1]]
    if i>=2 and (t[i-1]=='of' or t[i-1].isdigit() and int(t[i-1])<=31):return MONTH.get(t[i-2],0)
    return 0
def quantity(q,d):
    qt,dt=q[2],d[2]
    dt=source_terms(q,d)
    if set(dt)&FAMILY or set(qt)&FAMILY:return
    if set(dt+qt)&{'again','elsewhere','another','additional','previously','subsequent','separately'}:return
    if ambiguous(q[1],qt) or ambiguous(d[1],dt):return
    claims=list(values(qt))
    if any(k=='year' for _,k,_,_ in claims) and len(claims)>1:
        # Do not drop an explicit day or a second restriction.
        if any(k=='count' for _,k,_,_ in claims):return
        ranks=[j for j,k,_,_ in claims if k=='rank']
        if len(ranks)==1 and all(v[3] in {z[3] for z in values(dt) if z[1]=='year'} for v in claims if v[1]=='year'):
            claims=[v for v in claims if v[1]=='rank']
    if len(claims)!=1:return
    j,k,op,x=claims[0]
    if k=='year' and re.search(r'\d\s*[-–—/]+\s*\d',q[1]+' '+d[1]):return
    if not comparable(qt,dt):return
    qt_terms=[w for w in content(qt) if not numeric(w) and w not in MONTH]
    dt_terms=content(dt)
    if not qt_terms or qt_terms[0] not in dt_terms:return
    if set(qt_terms)-set(dt_terms) and len(qt_terms)<4:return
    if len(set(qt_terms)-set(dt_terms))>1:return
    options=[v for v in values(dt) if v[1]==k]
    if k=='count' and len(options)>1:
        options=[v for v in options if qt[j+1:j+2] and dt[v[0]+1:v[0]+2]==qt[j+1:j+2]]
    if k=='year':
        options=[v for v in options if v[3]>=1000]
        if len({v[2:] for v in options})==1:options=options[:1]
        if month(qt,j):
            options=[v for v in options if month(dt,v[0])]
            if len(options)>1:
                options=[v for v in options if (near(qt,j,6)&DATE_CUES)&near(dt,v[0],6)]
    if len(options)!=1:return
    i,_,other,y=options[0]
    if other!='=':return
    if k=='year' and month(qt,j):
        r=j-2 if qt[j-1]=='of' else j-1
        if qt[r-1:r] in (('after',),('before',)):op='>' if qt[r-1]=='after' else '<'
        x=x*12+month(qt,j);y=y*12+month(dt,i)
    a,b=near(qt,j,6),near(dt,i,7)
    if not a&b or (a&UNIT)!=(b&UNIT):return
    if k=='year':
        if a&DATE_CUES and not a&b&DATE_CUES:
            if not ('release' in a and 'publish' in dt_terms and {'game','book','novel'}&a&set(dt_terms)):return
        if not (a&b&DATE_CUES or len(a&b)>=2 or ('release' in a and 'publish' in dt_terms and len(a&set(dt_terms))>=3)):return
        if set(dt)&{'again','another','subsequent','previously','later','edition','elsewhere'}:return
        if {'born','death'}<=set(content(dt)):return
        # A simple subject with a personal date must be the subject of this event.
        if {'born','death'}&set(qt_terms):
            event=next(w for w in qt_terms if w in ('born','death'))
            if event not in dt_terms or dt_terms.index(qt_terms[0])>dt_terms.index(event):return
            if dt_terms[0]!=qt_terms[0] and qt_terms[0] not in content(parse(d[0])[2]):return
    else:
        # Require the counted noun in its local context on both sides.
        def head(t,index):
            parts=[root(s) for s in t[index+1:index+4] if s not in IGNORE]
            return parts[0] if parts else ''
        if not head(qt,j) or head(qt,j)!=head(dt,i):return
        if k=='count' and op=='=' and head(qt,j) not in UNIT and x==1:return
    return ('support' if same_number(x,y,op) else 'oppose'),k
def literal(q,d):
    a=q[2];b=d[2]
    if len(a)<2 or CONDITIONAL.search(q[1]) or CONDITIONAL.search(d[1]):return
    if a==b:return 'support','literal'
    if 'may' in a+b or set(a+b)&{'some','many','often','sometimes','each'}:return
    if set(a+b)&{'or','but','except','only','until','every','all','any','unless'}:return
    if set(a+b)&NEG:
        if set(a+b)&(NEG-{'not'}):return
        if a.count('not')+b.count('not')!=1:return
        neg=a if 'not' in a else b
        if neg.index('not')==0 or neg[neg.index('not')-1] not in ('did','do','does','is','are','was','were','has','have','had','can','will'):return
        if tuple(w for w in a if w!='not')==tuple(w for w in b if w!='not'):
            return 'oppose','explicit denial'
        return
    if len(a)==len(b) and 'and' not in a+b:
        delta=[(x,y) for x,y in zip(a,b) if x!=y]
        if len(delta)==1 and root(delta[0][1]) in ALTS.get(root(delta[0][0]),set()):
            return 'oppose','opposite'
def interpret(q,raw):
    d=parse(raw)
    vote=literal(q,d) or quantity(q,d)
    cq=set(content(q[2]))
    cd=set(content(d[2]))
    return d,dict(stance=vote[0] if vote else 'unresolved',basis=vote[1] if vote else 'no decisive match',
                  coverage=round(len(cq&cd)/max(1,len(cq)),4))
def paired(q,left,right,relaxed=False):
    # Conditional inference from two closely aligned descriptions, never from a heading alone.
    if not left[0] or left[0]!=right[0]:return
    if any(ambiguous(x[1],x[2]) for x in (q,left,right)):return
    if not comparable(q[2],left[2]):return
    a,b=content(left[2]),content(right[2])
    terms=set(content(q[2]))
    if min(len(a),len(b))<3 or max(len(a),len(b))>100:return
    if not terms.intersection(content(parse(left[0])[2])):return
    if set(left[2]+right[2])&{'another','again','instead','elsewhere','subsequent','separately','additional','alternatively'}:return
    if a==b:return
    m=SequenceMatcher(None,a,b,autojunk=False)
    if m.ratio()<.56:return
    if len(terms&set(a))<.65*len(terms):return
    for kind,i,j,h,l in m.get_opcodes():
        if kind!='replace' or not i or not h or max(j-i,l-h)>5:continue
        x=set(a[i:j])-set(b)
        y=set(b[h:l])-set(a)
        if not terms&x or not y or terms&y:continue
        # Only a change with common context and a matching claim argument is relevant.
        common=set(a)&set(b)&terms
        if len(common)<2 or not (set(a[max(0,i-5):i]+a[j:j+5])&common):continue
        if any(ALTS.get(w,set())&y for w in terms&x) and len(x)==len(y)==1:return 'opposite terms'
        for w in terms&x:
            if numeric(w) and any(numeric(z) and form(z)==form(w) for z in y):
                if form(w)=='rank' and j<len(a) and l<len(b) and a[j]==b[l]:return 'changed ordinal'
        if relaxed and not any(numeric(z) for z in x|y):return 'possible substitution'
def resolve(claim,lines,ids,prior,strict=False,policy='standard'):
    if strict or not ids:return prior,dict(reason='preserve',sources=[],pair=None)
    q=parse(claim)
    sources=[];parsed={}
    for i in sorted(set(ids)):
        parsed[i],v=interpret(q,lines[i])
        sources.append(dict(line=i,**v))
    yes={s['line'] for s in sources if s['stance']=='support'}
    no={s['line'] for s in sources if s['stance']=='oppose'}
    trace=dict(reason='preserve',sources=sources,pair=None)
    if yes and no:
        trace['reason']='independent witnesses'
        return 'Both',trace
    if policy!='independent' and prior!='Both':
        pairs=[]
        for i,d in parsed.items():
            for j,e in parsed.items():
                if i==j or i in no or j in yes:continue
                why=paired(q,d,e,policy=='relaxed')
                if why:pairs.append((i,j,why))
        if pairs and len({(i,j) for i,j,_ in pairs})==1:
            i,j,why=pairs[0]
            trace.update(reason=why,pair=[i,j])
            return 'Both',trace
    if prior!='Both':
        decisive=[s for s in sources if s['stance']!='unresolved']
        if decisive and (len(decisive)==len(sources) or any(s['basis'] in ('explicit denial','literal') for s in decisive)):
            trace['reason']='one direction'
            return ('Yes' if yes else 'No'),trace
    return prior,trace
