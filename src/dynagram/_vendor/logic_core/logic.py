"""Explicit, static signed-logic cartridges for small finite rule sets.
The clinical or temporal record path never uses this module to grant permissions.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict,deque
from hashlib import sha256
from pathlib import Path
from threading import RLock
import math,json
from .controlled import Atom,Clause,Outside,compile_lines,norm,question,sentences

SCHEMA="dynagram.signed.v1"
class Limit(Exception):pass

@dataclass(frozen=True)
class Step:
    line:int
    body:tuple[Atom,...]
    depth:int

@dataclass(frozen=True)
class Finding:
    code:str
    reason:str
    refs:tuple[int,...]=()
    depth:int=0
    quality:str="strict"
    suggestion:str=""
    def __str__(self):
        return f"{self.code} · {self.reason} · sources {list(self.refs)}"

@dataclass(frozen=True)
class Candidate:
    claim:Atom
    score:float
    refs:tuple[int,...]

def digest(raw):return sha256(raw).hexdigest()
def encode(data):return json.dumps(data,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode("utf8")

def closure(clauses,forbidden,budget):
    # Semi-naive evaluation. Index a rule by one binding premise, then subscribe
    # to its missing grounded premises. No initial rule x entity Cartesian product.
    reached={}
    triggers=defaultdict(list)
    pending=defaultdict(list)
    agenda=deque()
    def put(a,src,body):
        if a[:3] in forbidden or a in reached:return
        reached[a]=Step(src,body,1+max((reached[b].depth for b in body),default=-1))
        agenda.append(a)
    def spend(n=1):
        budget[0]-=n
        if budget[0]<0:raise Limit
    for r in clauses:
        spend(1+len(r.body))
        if not r.body:put(r.head,r.line,())
        else:
            trigger=next((a for a in r.body if a.subject=="*"),r.body[0])
            triggers[trigger].append(r)
    def schedule(head,line,body,start):
        for j in range(start,len(body)):
            spend()
            if body[j] not in reached:
                pending[body[j]].append((head,line,body,j+1))
                return
        put(head,line,body)
    while agenda:
        key=agenda.popleft()
        spend()
        for job in pending.pop(key,()):schedule(*job)
        for trigger in (key,key._replace(subject="*")):
            for r in triggers.get(trigger,()):
                spend(len(r.body)+1)
                schedule(r.head.bound(key.subject),r.line,tuple(p.bound(key.subject) for p in r.body),0)
    return reached

def trail(db,a):
    """Iterative DAG traversal. Return supporting sentences in derivation order."""
    stack=[(a,False)]
    visited=set()
    answer=[]
    while stack:
        key,exit=stack.pop()
        if exit:
            answer.append(db[key].line)
        elif key not in visited:
            visited.add(key)
            stack.append((key,True))
            stack.extend((p,False) for p in reversed(db[key].body))
    return tuple(dict.fromkeys(answer))

def conflict_trail(db,root):
    """Include both sides of a disputed supporting premise, even several hops back."""
    refs=list(trail(db,root))
    todo=[root]
    visited=set()
    while todo:
        a=todo.pop()
        if a in visited:continue
        visited.add(a)
        todo.extend(db[a].body)
        if a.opposite() in db:
            refs.extend(trail(db,a.opposite()))
            todo.append(a.opposite())
    return tuple(dict.fromkeys(refs))

class LogicCartridge:
    """A local source plus a derived, read-only-by-convention evidence index."""
    def __init__(self,text,*,mode="strict",steps=250000,infer=True):
        if not isinstance(text,str) or len(text)>4_000_000:raise ValueError("Invalid input or source too large")
        if type(steps)!=int or not 1<=steps<=5_000_000 or type(infer)!=bool:raise ValueError("Invalid budget or mode")
        self.source=text
        self.mode=mode
        self.infer=infer
        self.limit=steps
        self.lines=sentences(text)
        self.pin=digest(self.pack())
        self.literal=defaultdict(list)
        for i,line in enumerate(self.lines,1):
            if line.endswith("."):self.literal[norm(line)].append(i)
        compiled,missed=compile_lines(self.lines,mode)
        self.clauses=tuple(compiled)
        self.missed=tuple(missed)
        self.truncated=False
        self.index=defaultdict(list)
        budget=[steps]
        clauses=self.clauses if infer else tuple(x for x in self.clauses if not x.body)
        try:
            self.raw=closure(clauses,set(),budget)
            self.contested={a[:3] for a in self.raw if a.opposite() in self.raw}
            self.clean=closure(clauses,self.contested,budget) if self.contested else self.raw
        except Limit:
            self.truncated=True
            self.raw=self.clean={}
            self.contested=set()
        self.spent=min(steps,steps-budget[0])
        for a in self.clean:
            for pos in range(3):self.index[(pos,*a[:pos],*a[pos+1:3])].append(a)
        self._relations=sorted({a.relation for a in self.clean})

    def pack(self):
        return encode(dict(schema=SCHEMA,text=self.source,mode=self.mode,steps=self.limit,infer=self.infer))
    def save(self,path):
        raw=self.pack()
        if digest(raw)!=self.pin:raise ValueError("Changed cartridge")
        with Path(path).open("xb") as f:f.write(raw)
        return self.pin
    @classmethod
    def open(cls,path,*,expected_pin):
        raw=Path(path).read_bytes()
        if digest(raw)!=expected_pin:raise ValueError("Untrusted content")
        payload=json.loads(raw)
        if payload.pop("schema")!=SCHEMA:raise ValueError("Unsupported schema")
        obj=cls(**payload)
        if obj.pin!=expected_pin:raise ValueError("Noncanonical source")
        return obj
    def profile(self):
        return dict(pin=self.pin,mode=self.mode,lines=len(self.lines),missed=len(self.missed),
            direct=sum(not r.body for r in self.clauses),rules=sum(bool(r.body) for r in self.clauses),
            usable=len(self.clean),contested=len(self.contested),spent=self.spent,truncated=self.truncated,
            relations=self._relations[:8])
    def find(self,subject=None,relation=None,target=None,*,positive=True,preferences=None,limit=50):
        """Any two known slots activate the third. Optional hints only order equal depths."""
        slots=[norm(x) if x is not None else None for x in (subject,relation,target)]
        if slots.count(None)!=1 or not 1<=limit<=1000:raise ValueError("Supply two slots and a valid limit")
        if self.truncated or self.missed or self.mode!="strict":return []
        i=slots.index(None)
        slots.pop(i)
        def weight(a):
            x=(preferences or {}).get(a[i],0.0)
            x=min(1,max(-1,x)) if type(x) in (int,float) and math.isfinite(x) else 0
            return 1/(1+self.clean[a].depth+0.05*(1-x))
        items=[a for a in self.index.get((i,*slots),()) if a.positive==positive]
        return [Candidate(a,weight(a),trail(self.clean,a)) for a in sorted(items,key=lambda a:(-weight(a),a))[:limit]]
    def check(self,a):
        if not isinstance(a,Atom):raise TypeError("Expected an Atom")
        if self.truncated:return Finding("X","budget")
        if self.missed and self.mode=="strict":return Finding("X","incomplete input")
        b=a.opposite()
        if a[:3] in self.contested:
            return Finding("CONFLICT","both polarities",tuple(dict.fromkeys(trail(self.raw,a)+trail(self.raw,b))),quality=self.mode)
        for result,k in [("Y",a),("N",b)]:
            if k in self.clean:
                return Finding(result,"rule" if self.clean[k].body else "direct",trail(self.clean,k),self.clean[k].depth,self.mode)
            if k in self.raw:return Finding("CONFLICT","depends on disputed evidence",conflict_trail(self.raw,k),quality=self.mode)
        return Finding("U","neither side derived",quality=self.mode)
    def ask(self,text):
        if not isinstance(text,str) or not text.strip() or len(text)>512:return Finding("X","invalid question")
        if self.truncated:return Finding("X","budget")
        if self.missed and self.mode=="strict":
            # A quoted line is a retrieval result. Never claim completion of a proof.
            ids=self.literal.get(norm(text))
            if ids and not text.endswith("?"):
                try:q=question(text)
                except Outside:q=None
                if q and (q.opposite() in self.raw or q[:3] in self.contested):
                    return Finding("CONFLICT","opposing evidence")
                return Finding("Y","verbatim premise",(ids[0],),quality="literal")
            return Finding("X","incomplete input")
        try:return self.check(question(text))
        except Outside:return Finding("X","unsupported question")
    def explain(self,text):
        hit=self.ask(text)
        return dict(verdict=hit.code,route=hit.reason,quality=hit.quality,pin=self.pin,depth=hit.depth,
                    evidence=[dict(line=i,text=self.lines[i-1]) for i in hit.refs])

class LogicSession:
    """Swap independent static records. A proposal is never used to mutate proof state."""
    def __init__(self,cart,*,reader=None,budget=0):
        if type(budget)!=int or budget<0:raise ValueError("Invalid reader budget")
        self.lock=RLock()
        self.reader=reader
        self.remaining=budget
        self.calls=0
        self.swap(cart)
    def swap(self,cart):
        if not isinstance(cart,LogicCartridge):raise TypeError("Expected a logic cartridge")
        with self.lock:self.cart=cart
    def ask(self,q,*,consult=False):
        with self.lock:
            c=self.cart
            hit=c.ask(q)
            if (not consult or not self.reader or not self.remaining or hit.code not in ("U","X")
                or hit.reason in ("budget","invalid question") or c.contested):return hit
            self.calls+=1
            self.remaining-=1
            try:proposal=self.reader(q,c.source,c.profile())
            except Exception:proposal=None
            if self.cart is not c:return Finding("X","cartridge changed")
            if type(proposal)!=str or proposal not in ("Y","N","U"):return hit
            return Finding(hit.code,hit.reason,hit.refs,hit.depth,hit.quality,proposal)
