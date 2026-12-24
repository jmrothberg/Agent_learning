// Draw a topological map from the player's actual movements. A return command
// must be listed by the destination itself. Never assume compass symmetry.
import {definitions,landmark,scenery} from './illuminations.mjs'
import {travelWord} from './intent.mjs'
const steps={east:[1,0],west:[-1,0],south:[0,1],north:[0,-1],up:[0,-1],down:[0,1],
 ne:[1,-1],nw:[-1,-1],sw:[-1,1],se:[1,1],in:[1,0],out:[-1,0]}
const short=s=>s.slice(0,5)
function direction(cmd,exits,to){
 const word=cmd.split(' ').at(-1)
 return ({n:'north',s:'south',e:'east',w:'west',d:'down',u:'up'}[word]||
   (steps[word]?word:exits.find(e=>e[1]===to)?.[0].find(w=>steps[w]))||word)
}
function route(graph,start,end){
 if(start===end)return []
 const queue=[[start,[]]], seen=new Set([start])
 for(const [id,path] of queue){
  for(const edge of graph.get(id)?.values()||[]){
   if(seen.has(edge.to))continue
   const next=path.concat(edge)
   if(edge.to===end)return next
   queue.push([edge.to,next]);seen.add(edge.to)
  }
 }
 return null
}
export function chart(locations,trail,passages){
 const nodes=new Map(),graph=new Map(),links=new Map(),used=new Set()
 function place(id,origin,compass){
  if(nodes.has(id)||!locations[id])return
  const [a,b]=steps[compass]||[1,0]
  const near=nodes.get(origin)
  const col=near?near.col+a:0,row=near?near.row+b:0
  // Keep earlier rooms in place as new ones are discovered.
  for(let radius=0;;radius++){
   for(let y=-radius;y<=radius;y++)for(let x=-radius;x<=radius;x++){
    if(Math.max(Math.abs(x),Math.abs(y))!==radius||used.has([col+x,row+y].join()))continue
    used.add([col+x,row+y].join())
    nodes.set(id,{id,key:locations[id].key,col:col+x,row:row+y,index:nodes.size+1})
    graph.set(id,new Map())
    return
   }
  }
 }
 place(trail[0])
 for(const [from,to,input] of passages){
  if(!from||!to||from===to||!locations[from]||!locations[to])continue
  const exits=locations[from].exits
  const dir=direction(input,exits,to)
  place(from);place(to,from,dir)
  if(/^(yes|no|y|n|quit)$/.test(input))continue
  // Resurrection, forced relocation and BACK are not reproducible routes.
  const match=exits.find(([vs,dest])=>dest===to&&vs.some(v=>[short(dir),short(input)].includes(v)))||
    exits.find(([,dest])=>dest===to)
  const cmd=match?travelWord(match[0]):dir
  const traveled=match||exits.some(([vs])=>vs.includes(short(dir))||vs.includes(short(input)))
  if(!traveled||/^(?:jump|kill|attack|yes|no|y|n|back|quit)$/.test(cmd))continue
  graph.get(from).set(to,{from,to,cmd,known:true})
  links.set([Math.min(from,to),Math.max(from,to)].join(),[from,to])
  if(!graph.get(to).has(from)){
   const reverse=locations[to].exits.find(([vs,dest])=>dest===from&&!vs.includes('jump'))
   if(reverse)graph.get(to).set(from,{from:to,to:from,cmd:travelWord(reverse[0]),known:false})
  }
 }
 for(const id of trail)place(id)
 return {nodes,links,graph,path:(a,b)=>route(graph,a,b)}
}

function html(parent,tag,cls,text){
 const el=document.createElement(tag)
 if(cls)el.className=cls
 if(text)el.textContent=text
 parent.append(el)
 return el
}
function svg(parent,tag,attrs){
 const el=document.createElementNS('http://www.w3.org/2000/svg',tag)
 for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v)
 parent.append(el)
 return el
}
export function drawMap(parent,atlas,here,title,trail){
 const nodes=[...atlas.nodes.values()], byId=atlas.nodes
 const bar=html(parent,'div','atlasBar')
 html(bar,'span','',nodes.length+(nodes.length===1?' discovery':' discoveries')+'    ✦    '+atlas.links.size+' passages')
 const dest=html(bar,'select')
 dest.setAttribute('aria-label','Find a discovered place')
 for(const n of nodes)dest.add(new Option(n.index+' · '+title(n.id),n.id))
 const viewport=html(parent,'div','mapWindow')
 const minX=Math.min(...nodes.map(n=>n.col)),minY=Math.min(...nodes.map(n=>n.row))
 const cols=Math.max(...nodes.map(n=>n.col))-minX+1
 const padX=Math.max(29,(790-cols*182)/2)
 const width=cols*182+2*padX
 const rows=Math.max(...nodes.map(n=>n.row))-minY+1
 const padY=Math.max(19,(415-rows*134)/2)
 const height=rows*134+2*padY
 const paper=html(viewport,'div','paper')
 const picture=svg(paper,'svg',{width,height,viewBox:'0 0 '+width+' '+height,'aria-label':'Explored passages'})
 const xy=id=>[(byId.get(id).col-minX)*182+91+padX,(byId.get(id).row-minY)*134+77+padY]
 picture.innerHTML=definitions()+scenery(width,height,nodes.map(n=>xy(n.id)))
 for(const [a,b] of atlas.links.values()){
  const [x,y]=xy(a),[u,v]=xy(b)
  const dx=u-x,dy=v-y,sign=(a+b)%2?-1:1
  const long=Math.abs(dx)>182||Math.abs(dy)>134
  const bend=sign*(long?120:28),mx=(x+u)/2,my=(y+v)/2
  const d=long?`M${x},${y} Q${mx+(dy?bend:0)},${my+(dy?0:bend)} ${u},${v}`:
    `M${x},${y} C${x+dx*.32+(dy?bend:0)},${y+dy*.32+(dx?bend:0)} ${x+dx*.66-(dy?bend:0)},${y+dy*.66-(dx?bend:0)} ${u},${v}`
  svg(picture,'path',{d,class:'oldRoad'})
  svg(picture,'path',{d,class:'track'})
  if(trail.length>1&&[a,b].includes(here)&&[a,b].includes(trail.at(-2))){
   const trailLine=svg(picture,'path',{d,fill:'none'})
   const length=trailLine.getTotalLength()
   for(let i=0;i<8;i++){
    const distance=length*(b===here?.28+.062*i:.72-.062*i)
    const pt=trailLine.getPointAtLength(distance)
    const pt2=trailLine.getPointAtLength(distance+(b===here?1:-1))
    const angle=Math.atan2(pt2.y-pt.y,pt2.x-pt.x)*180/Math.PI+90
    svg(picture,'path',{d:'M-3 0Q-6-9 0-9T3 0ZM-3 2H3Q3 8 0 8T-3 2',class:'steps',
     transform:`translate(${pt.x} ${pt.y}) rotate(${angle}) translate(${i%2?4:-4} 0) scale(.65)`,
     style:'animation-delay:'+i*.24+'s'})
   }
  }
 }
 const pins=[]
 for(const n of nodes){
  const [x,y]=xy(n.id)
  const pin=html(paper,'button','pin')
  pin.style.left=x+'px';pin.style.top=y+'px'
  pin.title=title(n.id)
  const icon=svg(pin,'svg',{viewBox:'-63 -73 126 87','aria-hidden':'true'})
  icon.innerHTML=landmark(n.id,n.key)
  if(n.id===here){
   pin.classList.add('here')
   html(pin,'span','banner','YOU')
  }
  html(pin,'strong','',title(n.id))
  pin.onclick=()=>select(n.id)
  pins.push([pin,n.id])
 }
 const compass=html(parent,'div','rose')
 compass.innerHTML='<svg viewBox="-53 -62 106 115" aria-hidden="true"><circle r="36" fill="#e2c38b" stroke="#554029"/><circle r="32" stroke="#725130" stroke-dasharray="1 3" stroke-width="3" fill="none"/>'+
  Array.from({length:8},(_,i)=>'<g transform="rotate('+i*45+') scale('+(i%2?.61:1)+')"><path d="M-7 0L0-46 7 0Z" fill="#ffedc5" stroke="#4b301d"/><path d="M0-46L0 0H7Z" fill="'+(i?'#573e25':'#942b20')+'"/></g>').join('')+
  '<circle r="5" fill="#e7b153" stroke="#3a2415"/><text y="-49" text-anchor="middle" fill="#673c20" font-size="14" font-weight="bold">N</text></svg>'
 const controls=html(parent,'div','mapControls')
 const zoomOut=html(controls,'button','','−'),zoomIn=html(controls,'button','','+')
 zoomOut.title='Zoom out';zoomIn.title='Zoom in'
 const center=html(controls,'button','','Find me')
 const fit=html(controls,'button','','Fit all')
 const note=html(controls,'span')
 let zoom=1,fitAll=false,focus=here
 function scale(z,id=focus,fitMode=false){
  fitAll=fitMode
  zoom=Math.min(1.65,Math.max(.08,z))
  paper.style.zoom=zoom
  paper.style.width=width+'px';paper.style.height=height+'px'
  const [x,y]=xy(id)
  viewport.scrollLeft=x*zoom-viewport.clientWidth/2
  viewport.scrollTop=y*zoom-viewport.clientHeight/2
 }
 center.onclick=()=>{select(here);scale(1)}
 fit.onclick=()=>scale(Math.min(viewport.clientWidth/width,viewport.clientHeight/height,1.24),here,true)
 zoomIn.onclick=()=>scale(zoom*1.25)
 zoomOut.onclick=()=>scale(zoom/1.25)
 function select(id){
  focus=id
  dest.value=id
  for(const [pin,i] of pins)pin.setAttribute('aria-pressed',String(i===id))
  const count=trail.filter(x=>x===id).length
  note.textContent=title(id)+'  ·  '+count+(count===1?' visit':' visits')
 }
 select(here)
 dest.onchange=()=>{select(+dest.value);scale(1)}
 let drag
 viewport.onpointerdown=e=>{
  if(e.pointerType!=='mouse'||e.target.closest('button'))return
  viewport.setPointerCapture(e.pointerId)
  drag=[e.clientX+viewport.scrollLeft,e.clientY+viewport.scrollTop]
 }
 viewport.onpointermove=e=>{
  if(!drag)return
  viewport.scrollLeft=drag[0]-e.clientX;viewport.scrollTop=drag[1]-e.clientY
 }
 viewport.onlostpointercapture=()=>{drag=null}
 const refresh=()=>{
  const ratio=Math.min(viewport.clientWidth/width,viewport.clientHeight/height)
  if(fitAll||ratio>=.68)fit.onclick()
  else scale(.9)
 }
 refresh()
 const observer=new ResizeObserver(()=>{
  if(!viewport.isConnected||parent.closest('[hidden]'))observer.disconnect()
  else refresh()
 })
 observer.observe(viewport)
}

export function drawHelp(parent,atlas,here,title,goal,go){
 const nodes=[...atlas.nodes.values()].filter(n=>n.id!==here)
 if(!nodes.length)return
 html(parent,'small','','Find a way back')
 const dest=html(parent,'select','returnTo')
 dest.setAttribute('aria-label','Route destination')
 for(const n of nodes)dest.add(new Option(n.index+' · '+title(n.id),n.id))
 const guide=html(parent,'div','mapGuide')
 function select(id){
  dest.value=id
  const route=atlas.path(here,id)
  guide.replaceChildren()
  if(!route)return void html(guide,'p','','No known route back from here. Some passages only go one way.')
  const heading=html(guide,'div','routeHeader')
  html(heading,'strong','',title(id)+' · '+route.length+(route.length===1?' move':' moves'))
  const next=html(heading,'button','gold','Go '+route[0].cmd+' →')
  next.onclick=()=>go(route[0],id)
  const list=html(guide,'ol')
  for(const step of route){
   const li=html(list,'li')
   html(li,'b','',step.cmd.toUpperCase())
   li.append(' → '+title(step.to)+(step.known?'':' *'))
  }
  html(guide,'div','legend','* Return inferred from the room’s exits. Locks, hazards and changing paths still apply.')
 }
 select(nodes.some(n=>n.id===goal)?goal:nodes[0].id)
 dest.onchange=()=>select(+dest.value)
}
