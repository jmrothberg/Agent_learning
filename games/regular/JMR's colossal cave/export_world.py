from pathlib import Path
import yaml,json
d=yaml.safe_load(Path("engine/adventure.yaml").read_text())
L={k:i for i,(k,v) in enumerate(d["locations"])}
V={k:(v.get('words') or [''])[0] for k,v in d['motions']}
for k,v in d['motions']:
 for w in v.get('words') or []:V.setdefault(w.upper(),w)
locations=[]
for name,v in d['locations']:
 locations.append(dict(key=name[4:],desc=(v.get("description") or {}).get("long"),exits=[[[V.get(a,a.lower()) for a in t['verbs']],L.get(t["action"][1],-1)] for t in v.get("travel",[]) if t.get('verbs') and t['action'][0]!='speak'],hints=[h['hint'] for h in v.get('hints',[]) if 'hint' in h]))
items=[]
for key,v in d["objects"]:
 items.append(dict(key=key,label=(v.get("inventory") or key).strip('*'),words=v.get('words') or [],treasure=v.get('treasure',False)))
Path('site/world.json').write_text(json.dumps(dict(locations=locations,items=items),ensure_ascii=False))

# Preserve every original synonym for input (the renderer only needs one).
lexicon = {key: [v['words'] for _, v in d[key] if v and v.get('words')]
           for key in ('motions', 'actions')}
Path('site/lexicon.json').write_text(json.dumps(lexicon, ensure_ascii=False))
