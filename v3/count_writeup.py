import re,sys
md=open(sys.argv[1]).read()
strict=len(re.findall(r"\S+",md))
plain=re.sub(r"!\[.*?\]\(.*?\)"," ",md); plain=re.sub(r"[#*|>]+|(?<!\w)[-:]+(?!\w)"," ",plain)
words=len([w for w in re.findall(r"\S+",plain) if re.search(r"[A-Za-z0-9]",w)])
figs=len(re.findall(r"!\[Figure",md)); tables=len(re.findall(r"^\|---",md,re.M))
bad=re.findall(r"(?i)\b(pick\w*|round\w*|slot\w*|draft capital)\b",md.replace("Draft slot, pick and round are not used",""))
comps=re.findall(r"(?i)\bcomps\b|athletic comp",md)
print(f"strict tokens {strict} | words only {words} | visuals {figs} figures + {tables} tables = {figs+tables} | H1: {md.lstrip().startswith('# ')} | bad {bad} comps {comps} | ND {md.count('NOT DETECTED (low power)')}")
