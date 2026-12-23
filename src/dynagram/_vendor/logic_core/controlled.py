"""Restricted English front end. No online vocabulary search or opinion-based aliasing."""
from __future__ import annotations
from typing import NamedTuple
import re
from dataclasses import dataclass

class Atom(NamedTuple):
    subject:str
    relation:str
    target:str
    positive:bool=True
    def opposite(self):return self._replace(positive=not self.positive)
    def bound(self,who):return self._replace(subject=who) if self.subject=="*" else self

@dataclass(frozen=True)
class Clause:
    body:tuple[Atom,...]
    head:Atom
    line:int

class Outside(ValueError):pass

_reserved=set("never almost perhaps or possibly possibly may might must could would shall unless no without neither nor only if before after except believed either probably rarely always sometimes not then and despite should can maybe usually seems plans will was were had sometimes".split())
_var={"someone","something","they","it"}
def norm(s):
    return " ".join(s.casefold().split()).strip().rstrip(".?!")
def sentences(text):
    return tuple(x.strip() for x in re.split(r"(?<=[.!?;])\s+|\n+",text.strip()) if x.strip())
def token(x):
    if not re.fullmatch("[a-z][a-z0-9_-]*",x) or x in _reserved:raise Outside(x)
    return x
def bare(x):
    x=re.sub(r"^(?:the|a|an) ","",x)
    return token(x)
def singular(s):
    token(s)
    if s.endswith("ies"):return s[:-3]+"y"
    if s.endswith(("sses","uses","ches","shes","xes","zes")):return s[:-2]
    if s.endswith("s") and not s.endswith(("us","ss","is")):return s[:-1]
    return s
def verb(s):
    # Regular third-person singular, plus have. Never generalize between senses.
    token(s)
    if s in ("is","are","do","does","be","am","did","hasn't","cannot","wants","gets","isn't"):raise Outside(s)
    if s=="has":return "have"
    if s.endswith("ies"):return s[:-3]+"y"
    if s.endswith(("sses","ches","shes","xes","zzes","oes")):return s[:-2]
    if s.endswith("s") and not s.endswith("ss"):return s[:-1]
    return s

def atom(fragment, *, rule=False, default=None):
    s=fragment.replace("bald eagle","bald_eagle")
    if default and re.fullmatch(r"(?:not )?[\w-]+",s):
        return Atom(default,"is",bare(s.removeprefix("not ")),not s.startswith("not "))
    s=s.removeprefix("the ")
    m=re.fullmatch(r"([\w-]+) (?:is|are) (not )?(.+)",s)
    if m:
        who,negative,obj=m.groups()
        rel="is"
    else:
        m=re.fullmatch(r"([\w-]+) ((?:does|do|did) not )?([\w-]+) (.+)",s)
        if not m:raise Outside(s)
        who,negative,r,obj=m.groups()
        rel=verb(r) if not negative else token(r)
    who=token(who)
    if who in _var:
        if not rule:raise Outside(s)
        who="*"
    if who in ("all","every","each","any","some","he","she","nobody","everybody","nothing"):raise Outside(s)
    return Atom(who,rel,bare(obj),not negative)

def parse(s,line=1):
    s=norm(s)
    if s.startswith("if "):
        parts=s[3:].split(" then ")
        if len(parts)!=2:raise Outside(s)
        body=[]
        for frag in parts[0].split(" and "):
            body.append(atom(frag,rule=True,default=body[0].subject if body else None))
        h=atom(parts[1],rule=True)
        if h.subject=="*" and not any(x.subject=="*" for x in body):raise Outside(s)
        return Clause(tuple(body),h,line)
    m=re.fullmatch(r"(?:all )?(.+?) (?:things|people) are (not )?([\w-]+)",s)
    if m:
        body=tuple(Atom("*","is",token(t)) for t in re.split(r", (?:and )?| and ",m[1]))
        return Clause(body,Atom("*","is",token(m[3]),not m[2]),line)
    # Universal class membership or attribute rule. Explicitly tagged mode only.
    m=re.fullmatch(r"(?:(?:each|every) ([\w-]+) is |(?:all )?([\w-]+) are )(not )?(a |an )?([\w-]+)",s)
    if m:
        lhs=m[1] or singular(m[2])
        rhs=m[5]
        if m[2] and not m[4] and rhs.endswith("s"):rhs=singular(rhs)
        return Clause((Atom("*","is",token(lhs)),),Atom("*","is",token(rhs),not m[3]),line)
    return Clause((),atom(s),line)

def question(s):
    if len(s)>512:raise Outside("long query")
    s=norm(s).removeprefix("is the following statement true or false? ")
    s=s.replace("bald eagle","bald_eagle")
    m=re.fullmatch(r"is (?:the )?([\w-]+) (.+)",s)
    if m:s=m[1]+" is "+m[2]
    m=re.fullmatch(r"(?:does|did|do) (?:the )?([\w-]+) (not )?([\w-]+) (.+)",s)
    if m:
        return atom(m[1]+" does not "+m[3]+" "+m[4])._replace(positive=not m[2])
    c=parse(s)
    if c.body:raise Outside("requires an atomic question")
    return c.head

# Exploratory transfer of the earlier lab's closed attribute vocabulary.
ATTRS=set("green cold big blue kind round nice young rough red smart quiet furry white".split())
NAMES=set("alan anne bob charlie dave eric erin fiona fred gary harry".split())
def attributes(lines):
    out=[]
    uncertain=[]
    focus=None
    for i,line in enumerate(lines,1):
        words=re.findall("[a-z]+",line.lower())
        names=[(j,w) for j,w in enumerate(words) if w in NAMES]
        props=[(j,w) for j,w in enumerate(words) if w in ATTRS]
        if not props or set(words)&{"not","never","unless","neither","without","isn","no"}:
            uncertain.append(i)
            continue
        if names or (focus and set(words[:4])&{"he","she","his","her","they"}):
            if names:focus=names[-1][1]
            for pos,value in props:
                who=next((w for j,w in reversed(names) if j<=pos),names[0][1] if names else focus)
                out.append(Clause((),Atom(who,"is",value),i))
        elif len(props)>1:
            focus=None
            seq=[v for _,v in props]
            if "if" in words and words.index("if")>props[0][0]:seq=seq[1:]+seq[:1]
            out.append(Clause(tuple(Atom("*","is",v) for v in seq[:-1]),Atom("*","is",seq[-1]),i))
        else:uncertain.append(i)
    return out,uncertain

def compile_lines(lines,mode):
    if mode=="attributes":return attributes(lines)
    if mode!="strict":raise ValueError("Unsupported grammar")
    out=[]
    missed=[]
    for i,s in enumerate(lines,1):
        try:
            if len(s)>1024 or s.endswith("?"):raise Outside(s)
            out.append(parse(s,i))
        except Outside:missed.append(i)
    return out,missed
