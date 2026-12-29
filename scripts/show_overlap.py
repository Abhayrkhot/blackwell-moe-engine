import json
R=[json.loads(l) for l in open('results/overlap.jsonl')]; R=[r for r in R if r['build']==R[-1]['build'] and 'error' not in r]
D={}
for r in R:
    k=r['key']
    if k['step']=='block': D.setdefault((k['E'],k['T']),{}).setdefault((k['kernel'][:4],k['mode']),[]).append((r['ms']*1e3,r['host_ms']*1e3,k['kernel']))
print("us: (E,T) then best kernel for bf16 fused/overlap/graph | fp4 fused/overlap/graph")
for s,d in D.items():
    print(s,[ [round(min(d[(p,m)])[0],1) if (p,m) in d else None for m in('fused','overlap','graph')] for p in('bf16','fp4_')],'host fp4',[round(min(d[('fp4_',m)])[1]) if ('fp4_',m) in d else None for m in('fused','overlap','graph')])
S={}
for r in R:
    k=r['key']
    if k['step']=='split': S.setdefault((k['E'],k['T'],k['skew']),{})[k['cut']]=r
for s,d in S.items():
    a=d.get(None); print(s,a and (a['biggest'],a['smallest'],round(a['ms_1sm']*1e3,1),round(a['ms_2sm']*1e3,1)),'split129',d.get(129,{}).get('ms'),'split257',d.get(257,{}).get('ms'))
