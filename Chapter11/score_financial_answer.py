"""Conservative final-answer verifier used to audit the historical FinQA results."""
import math
import re

SCALE={"thousand":1e3,"million":1e6,"billion":1e9}
BOX=re.compile(r"\\boxed\s*\{([^{}]*)\}")
FINAL=re.compile(r"(?:^|\n|\bthe\s+)(?:final\s+)?answer\s*(?:is|:)\s*([^\n]+)\s*$",re.I)
NUMBER=re.compile(r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+)\s*(%|percent|thousands?|millions?|billions?)?",re.I)

def quantity(raw):
    text=raw.strip().rstrip(".").strip().casefold()
    text=text.replace(r"\$","$").replace(r"\%","%").replace("−","-")
    text=text.removeprefix("$").strip()
    negative=text.startswith("(") and text.endswith(")")
    if negative: text=text[1:-1].strip().removeprefix("$").strip()
    m=NUMBER.fullmatch(text)
    if not m: return None
    value=float(m[1].replace(",",""))
    if negative: value=-abs(value)
    unit=(m[2] or "").rstrip("s").lower()
    return value,("%" if unit=="percent" else unit)

def verify(text,qa,tol=.001):
    boxes=BOX.findall(text)
    final=FINAL.search(text)
    raw=boxes[-1] if boxes else (final[1] if final else None)
    if raw is None: return False,"no explicit final answer"
    gold=qa["exe_ans"]
    if str(gold).lower() in ("yes","no"):
        return raw.strip().rstrip(".").lower()==str(gold).lower(),"yes/no"
    parsed=quantity(raw)
    if parsed is None: return False,"unparsed final answer"
    value,unit=parsed
    gold=float(gold)
    question=qa["question"].casefold()
    displayed=quantity(str(qa.get("answer","")))
    # FinQA stores some percentage answers as fractions and others as points.
    # Choose a representation from the annotated percentage, independent of the prediction.
    if unit=="%":
        if displayed and displayed[1]=="%" and gold!=0:
            shown=displayed[0]
            factor=.01 if abs(shown*.01-gold)<abs(shown-gold) else 1.
            value*=factor
        elif displayed and displayed[1]=="%" and gold==0:
            value*=.01
        else:
            return False,"percentage representation unconfirmed"
    elif unit in SCALE:
        scales=set(re.findall(r"\bin\s+(thousand|million|billion)s?\b",question))
        target=displayed[1] if displayed and displayed[1] in SCALE else next(iter(scales)) if len(scales)==1 else None
        if target is None: return False,"currency scale unconfirmed"
        value*=SCALE[unit]/SCALE[target]
    return abs(value-gold)<=tol*max(1.,abs(gold)),"numeric"

if __name__=="__main__":
    cases=[(r"\boxed{$(23,158)}",-23158,"",True),(r"\boxed{($23,158)}",-23158,"",True),
           (r"\boxed{380}",3.8,"",False),(r"\boxed{3.8%}",.038,"3.8%",True),
           (r"\boxed{3.8%}",3.8,"3.8%",True),(r"\boxed{3.8 million}",3.8,"",False),
           (r"\boxed{3.8 million}",3800,"3800 thousand",True),("Intermediate 3 and 8",8,"",False),
           (r"\boxed{1} then \boxed{2}",2,"",True),("The answer is yes.","yes","yes",True),
           (r"\boxed{0.0009}",0,"",True),(r"\boxed{5 or 6}",5,"",False),
           ("Final answer: .5.",0.5,"",True)]
    for generated,gold,answer,expected in cases:
        assert verify(generated,dict(exe_ans=gold,answer=answer,question="What is the result?"))[0]==expected
    print(f"{len(cases)} final-answer verifier fixtures passed.")
