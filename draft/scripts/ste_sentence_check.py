import re, sys
def clean(t):
    t=re.sub(r'%.*','',t); t=re.sub(r'\\begin\{(equation|multline|table|figure|tabular|itemize|enumerate)\*?\}.*?\\end\{\1\*?\}','',t,flags=re.S)
    t=re.sub(r'\$[^$]*\$','X',t); t=re.sub(r'\\(cite[pt]?|ref|label|texttt|textbf|emph|textsc|citet|S)\{([^}]*)\}',lambda m: 'X' if m.group(1) in('cite','citep','citet','ref','label') else m.group(2),t)
    t=re.sub(r'\\[a-zA-Z]+\*?','',t); t=re.sub(r'[{}~]',' ',t); return t
tot=0; long=[]
for f in sys.argv[1:]:
    t=clean(open(f).read())
    for s in re.split(r'(?<=[.?!])\s+(?=[A-Z(])',t):
        w=len(s.split())
        if w<3: continue
        tot+=1
        if w>25: long.append((w,f.split('/')[-1],' '.join(s.split())[:150]))
print(tot,'sentences;',len(long),'longer than 25 words')
for w,f,s in sorted(long,reverse=True)[:40]: print(w,f,s)
