// Translate language into original Adventure inputs. The engine checks *all*
// conditions, including locked passages, bottle contents and inventory limits.
const short = word => word.slice(0,5)
const compass = ['north','south','east','west','ne','nw','se','sw']
const expand = {build:'building',upwar:'up',inwar:'in',upstr:'upstream',downs:'downstream',
  d:'down',strea:'stream',depre:'depression',fores:'forest',outdo:'outdoors',outsi:'outside',
  stair:'stairs',cobbl:'cobbles',canyo:'canyon',debri:'debris',passa:'passage',forwa:'forward',
  entra:'entrance',surfa:'surface',fissu:'fissure',acros:'across',valle:'valley',tunne:'tunnel'}
export const full = w => expand[w]||w
export function travelWord(vs) {
  return full(vs.find(v=>compass.includes(v)) || vs.find(v=>['out','upwar','inwar','d'].includes(v)) || vs[0])
}
export function bottle(state) {
  return ['water','empty','oil'][state.objects[20][2]] || 'unknown'
}
// The same placement metadata drives the renderer and spatial commands.
export function tableSlot(room,i) {
  return room===3 ? [1,2,19,20].indexOf(i) : -1
}
const aliases = {
  1:['keyring'],2:['light','torch','flashlight'],3:['gate','hatch','grating','cover'],
  4:['birdcage'],8:['songbird'],11:['serpent'],19:['provisions','lunch'],
  20:['flask','canteen','container','bottle'],28:['ax'],39:['batteries']
}
const common = {
  1:['road','outside','outdoors'], 3:['building','house','well','wellhouse','well house','hut','cabin','brick building'],
  4:['valley','stream'],7:['slit'],8:['depression','grate'],9:['below the grate','cave entrance'],
  10:['cobble crawl'],11:['debris room'],13:['bird chamber'],14:['pit']
}
const specials = [
 [2,'on','Turn on the lamp'],[2,'off','Turn off the lamp'],
 [3,'unlock grate','Open the grate with the keys'],[3,'lock grate','Lock the grate'],
 [5,'wave rod','Wave the rod'],[8,'free bird','Release the bird'],
 [9,'open door','Open the door'],[9,'oil door','Oil the door'],
 [14,'open clam','Open the clam'],[15,'open oyster','Open the oyster'],
 [16,'read magazine','Read the magazine'],[19,'eat food','Eat food'],
 [20,'fill bottle','Fill or refill the bottle from the local source'],
 [20,'drink water','Drink water'],[20,'pour water','Pour out the water'],[20,'pour oil','Pour out the oil'],
 [24,'water plant','Water the plant'],[28,'throw axe','Throw the axe'],
 [31,'kill dragon','Attack dragon'],[35,'feed bear','Feed bear'],[35,'free bear','Release bear'],
 [42,'fill urn','Fill urn'],[49,'read sign','Read sign'],[62,'fly rug','Fly rug']
]
const movement=/^(?:(?:go|come|step|walk|run|move|climb|crawl|head|travel|proceed|make my way|follow|pass|return|cross|get|enter|exit|leave|descend|ascend)\b\s*)?(?:(?:straight|over|through|inside|into|in|to|towards?|along|back to|down to|up to|out of|on|past|at|the|a|an|that|this|little|small|brick|red|stone)\s+)*/
const clean = q=>q.replace(/^(?:(?:please|kindly|let's|let us|i (?:want|would like) to|(?:could|can|would|will) you|can i|could i|would you mind) +)+/,'')
  .replace(/ (?:please|for me|now|if you please)$/,'').replace(/\b(?:the|my|your|our|this|that|a|an) /g,'').trim()
const direction = {northwest:'nw',northeast:'ne',southwest:'sw',southeast:'se',upstairs:'up',downstairs:'down'}
export function createInterpreter({items,locations,lexicon,title}) {
 const motions=new Map(lexicon.motions.flatMap(group=>group.map(v=>[v,group])))
 const verbs=new Set(lexicon.actions.flat())
 const vocab=new Set([...verbs,...motions.keys(),...items.flatMap(o=>o.words)])
 const names=items.map((o,i)=>[...o.words,...(aliases[i]||[])])
 const spellings=vs=>[...new Set(vs.flatMap(v=>motions.get(v)||[v]).map(full))]
 return function interpret(q,state,visited) {
  const id=state.loc, here=locations[id], prop=i=>state.objects[i][2]
  const carried=i=>state.objects[i][0]===-1
  const visible=i=>!state.dark&&state.objects[i].slice(0,2).includes(id)
  const available=i=>carried(i)||visible(i)
  const cmd=command=>({command})
  const options=[], seen=new Set()
  function add(command,label,kind,also=[],object=0){
   if(!command||seen.has(command)||options.some(o=>o.label===label))return
   seen.add(command)
   options.push({command,label,kind,aliases:also,object})
  }
  const text=clean(q), tokens=text.split(' '), first=tokens[0]
  const exits=[]
  for(const [vs,to] of here.exits){
   if(!vs.length||vs.some(v=>['xyzzy','plugh','plove','jump'].includes(v)))continue
   const words=spellings(vs)
   const places=to>0&&(visited.includes(to)||id<=8&&to<=8)?[title(to).toLowerCase(),...(common[to]||[])]:[]
   const command=travelWord(vs)
   exits.push({vs,to,words,places,command})
   add(command,'Go '+command+(places.length?' to '+places[0]:''),'move', [...words,...places])
  }
  const candidates=items.map((_,i)=>i).filter(i=>i&&available(i)&&items[i].words.length&&![21,22].includes(i))
  for(const i of candidates){
   const o=items[i], label=i===8?'bird':o.label.toLowerCase()
   if(carried(i))add('drop '+o.words[0],'Drop '+label,'drop',names[i],i)
   else if(!state.objects[i][1])add('take '+o.words[0],'Take '+label,'take',[...names[i],'pick up','put in backpack'],i)
  }
  for(const [i,c,label] of specials)if(available(i)){
   if(c==='pour oil'&&prop(20)!==2||c==='pour water'&&prop(20)===2)continue
   add(c,label,'use',names[i],i)
  }
  add('back','Go back to the last room','move')
  add('inventory','Check carried items','info')
  add('score','Check points','info')
  add('look','Look around the room','info')
  const match=(i,s)=>s.split(' ').some(w=>names[i].includes(short(w))||names[i].includes(w))
  const matches=candidates.filter(i=>match(i,text))
  // A literal engine command takes precedence over expanded nouns, e.g.
  // LIGHT URN must not be redirected to the lamp.
  if(/^[a-z]'[a-z]{3}$/.test(q))return cmd(q)
  if(tokens.length===2&&verbs.has(short(first))&&items.some(item=>item.words.includes(short(tokens[1])))&&
     !['get','turn','go','walk','run','enter','follow','climb'].includes(first))return cmd(text)
  const multi=/\b(?:and then|then|after that|and|or)\b/.test(text)
  const query=/^(?:how|where|why|who|when|what|which|is|are|do|did|does|tell me|hello|hi|remember|help|hint|my name|call me|give me a hint|can you help)\b/
  if(query.test(q)&&!q.startsWith('do not ')&&!/\b(?:table|tabletop|desk|counter|bench)\b/.test(text))return {chat:true}
  if(/\b(?:don't|dont|do not|not|never|avoid|without|can't|cannot)\b/.test(text))return {note:'No action taken.'}
  if(/^(?:inventory|inv|i|check inventory|show inventory|list items|check bag|look in bag)$/.test(text))return cmd('inventory')
  if(/^(?:look around|look around here|describe room|inspect surroundings|look at room)$/.test(text))return cmd('look')
  if(/^(?:go |head |turn |walk |come |get )?back(?: again)?$/.test(text))return cmd('back')
  const take=/^(?:take|get|pick up|pick|grab|collect|carry|snag|pocket|stash|pack|fetch|gather|scoop up|catch|capture|put .+ (?:in|into) (?:bag|pack|inventory))\b/.test(text)
  const drop=/^(?:drop|discard|put down|put .+ down|leave behind|deposit|bank|set down)\b/.test(text)
  const travel=/^(?:walk|go|head|step|move|run|return|enter|exit|leave|follow|descend|ascend|crawl|pass|travel|climb|get (?:in|inside|into|out|to)|cross|make my way)\b/.test(text)
  const hasBottle=/\b(?:bottle|flask|canteen|jar|container)\b/.test(text)
  const alternatives=list=>({alternatives:list})
  const scope=i=>tableSlot(id,i)>=0?'table':'ground'
  const collect=options.filter(o=>o.kind==='take'&&![8,11,17,31,33,35,41].includes(o.object))
  const putDown=options.filter(o=>o.kind==='drop')
  function nameList(list){return list.map(o=>o.label.replace(/^(Take|Drop) /,'')).join(', ')}
  const group=/\b(all|every|everything|both|anything|stuff|supplies|objects|items|things|treasures|valuables|loot|contents)\b/
  const table=/\b(table|tabletop|desk|counter|bench)\b/.test(text)
  const floor=/\b(ground|floor)\b/.test(text)
  const scoped=list=>list.filter(o=>(!table||scope(o.object)==='table')&&(!floor||scope(o.object)==='ground'))
  if(table&&/^(?:what|look|inspect|examine|check|search|describe|show|read)\b/.test(text)){
   const there=scoped(collect)
   return {note:there.length?'On the table: '+nameList(there)+'.':id===3?'The table is clear.':'There’s no table in sight.'}
  }
  const bulkTake=take||/^(?:sweep|scoop|round up|put|gather up|load|loot|clear|bring|grab|snatch|pack up|snaffle)\b/.test(text)
  const bulkDrop=drop||/^(?:unload|empty (?:bag|pack|inventory)|put .+ (?:on|onto) (?:ground|floor))\b/.test(text)
  const isList=multi||/\b(?:all|everything|both|every|each|treasures|valuables|supplies|loot|stuff|things|objects|items)\b/.test(text)
  if((bulkTake||bulkDrop)&&!travel&&(isList||table||floor)&&!tokens.includes('or')){
   const mode=bulkDrop?'drop':'take'
   const pool=mode==='take'?scoped(collect):putDown
   const parts=text.split(/\b(?:except(?: for)?|apart from|other than|but(?: leave)?|excluding|save for)\b/)
   const include=parts.shift(),except=parts.join(' ')
   const named=pool.filter(o=>match(o.object,include))
   const exclude=pool.filter(o=>match(o.object,except))
   if(except&&!exclude.length)return {note:'I couldn’t identify what to leave out. Nothing moved.'}
   const category=/\b(treasures?|valuables?|loot)\b/.test(include)
   const broad=group.test(include)||/\b(each|everywhere)\b/.test(include)
   let selected=category?pool.filter(o=>items[o.object].treasure):named.length?named:broad?pool:[]
   if(broad&&!category&&!named.length){
    const scopeWords=include.replace(/^(?:pick up|put down|set down|round up|scoop up|gather up|\w+)\s*/,'')
    const unknown=scopeWords.split(' ').filter(w=>w&&!/^(?:it|up|all|each|every|single|everything|anything|both|objects?|items?|things?|stuff|supplies|contents|loose|available|portable|movable|can|carry|i|see|on|from|off|of|top|table|tabletop|desk|bench|counter|floor|ground|room|here|around|nearby|in|into|to|pack|backpack|inventory|bag|me|with|out|inside|lying|sitting|and)$/.test(w))
    if(unknown.length)return {note:'Which items do you mean? Nothing moved.'}
   }
   selected=selected.filter(o=>!exclude.includes(o))
   if(selected.length)return {batch:selected,mode}
   if(broad||table||floor)return {note:state.dark?'It’s too dark to see.':table?'Nothing matching on the table.':'Nothing matching here.'}
  }
  if(group.test(text)&&!query.test(q)&&!multi&&!/\b(except|apart|other|excluding|but)\b/.test(text)){
   // Unfamiliar verbs can still refer to groups. The model proposes an
   // operation on an explicit set, never an arbitrary string of commands.
   const groups=[]
   for(const [mode,pool] of [['take',scoped(collect)],['drop',putDown]]){
    if(!pool.length||table&&mode==='drop')continue
    groups.push({label:(mode==='take'?'Pick up ':'Put down ')+nameList(pool),aliases:[mode+' everything'],batch:pool,mode})
   }
   if(groups.length)return {options:groups}
  }
  if(multi){
   const choices=options.filter(o=>o.kind===(drop?'drop':'take')&&matches.some(i=>o.command.endsWith(' '+items[i].words[0])))
   if((take||drop)&&choices.length>1)return alternatives(choices)
   return {note:'Which objects do you mean? Try “take the keys and the lamp” or separate actions with “then”.'}
  }
  if(/^(?:fill|refill|top (?:off|up)|replenish|put (?:some )?(?:water|oil) (?:in|into)|scoop up water|collect water)\b/.test(text)
    && !/\burn\b/.test(text) && (hasBottle||/^(?:fill|refill)(?: up)?(?: (?:water|oil|it))?$/.test(text)||/^(?:scoop up water|collect water)$/.test(text)))return cmd('fill bottle')
  if(/^(?:drink|sip|take a? ?(?:sip|drink)|have (?:a )?(?:drink|sip)|quench thirst)\b/.test(text)&&!/(blood|oil|wine)/.test(text))return cmd('drink water')
  if(/^(?:empty|pour|dump|spill|water)\b/.test(text)&&/\b(?:water|plant|bottle|flask|oil|canteen)\b/.test(text)){
   if(/\bplant\b/.test(text)&&!tokens.includes('oil'))return cmd('water plant')
   return cmd(tokens.includes('oil')||!tokens.includes('water')&&prop(20)===2?'pour oil':'pour water')
  }
  if(/^(?:turn|switch|light|ignite|illuminate|extinguish|put out|douse|shut|blow out|lamp|lantern|flashlight|torch)\b/.test(text)&&match(2,text)&&!tokens.includes('urn')){
   if(/\b(off|out|extinguish|douse)\b/.test(text))return cmd('off')
   if(/\b(on|ignite|illuminate)\b/.test(text)||first==='light'&&tokens.length>1)return cmd('on')
  }
  if(/^(unlock|open|unlatch|lock|close|shut)\b/.test(text)&&match(3,text))return cmd(/^(lock|close|shut)/.test(text)?'lock grate':'unlock grate')
  if(/^(?:release|free|let|drop|set)\b/.test(text)&&match(8,text))return cmd('free bird')
  if(/^(?:catch|capture|take|put|cage|get)\b/.test(text)&&match(8,text)&&match(4,text))return cmd('take bird')
  if(/^(?:feed|give|offer)\b/.test(text)&&match(35,text))return cmd('feed bear')
  if(/^(?:wave|swing|shake)\b/.test(text)&&match(5,text))return cmd('wave rod')
  if(/^(?:eat|devour)\b/.test(text)&&match(19,text))return cmd('eat food')
  if(!travel&&(take||drop)){
   const ids=hasBottle?[20]:matches.filter(i=>drop?carried(i):visible(i))
   if(ids.length===1&&!/\b(?:off|out of|from|past)\b/.test(text))return cmd((drop?'drop ':'take ')+items[ids[0]].words[0])
  }
  if(/^(?:enter|go|head|step|walk|move|pass|get|come)(?: (?:inside|in|into|through))? (?:door|doorway|front door|entrance)$/.test(text)&&[1,3].includes(id))return cmd(id===1?'east':'out')
  if(/^(?:go |walk |step |get |head |come |move )?(?:out|outside|exit|leave)(?: (?:of )?(?:building|well house|house|room|cave|hut))?$/.test(text))return cmd('out')
  if(/^(?:enter|go inside|step inside|get inside|go in|head inside|walk in|walk inside|inside)$/.test(text))return cmd('in')
  if(/^(?:go |climb |head |walk )?(?:down|descend)(?: through| into)?(?: (?:grate|hole|pit|stairs|steps|cave))?$/.test(text))return cmd('down')
  if(/^(?:go |climb |head |walk )?(?:up|ascend)(?: through)?(?: (?:grate|hole|pit|stairs|steps))?$/.test(text))return cmd('up')
  if(id===8&&travel&&/\b(?:grate|cave|hole|underground|hatch)\b/.test(text))return cmd('down')
  if(/^(?:follow|go down|walk along|head down) (?:stream|water|creek|streambed)(?: downstream)?$/.test(text)&&exits.some(e=>e.vs.includes('downs')))return cmd('downstream')
  if(travel||/^(?:inside|outside|into|toward|towards)\b/.test(text)){
   const dest=text.replace(movement,'')
   if(direction[dest]||compass.includes(dest))return cmd(direction[dest]||dest)
   const e=exits.find(e=>e.words.includes(dest)||e.places.includes(dest))
   if(e)return cmd(e.command)
   if(dest&&/^(?:back|return|go back|take me back|head back)/.test(text)){
    const destId=visited.find(i=>title(i).toLowerCase()===dest||common[i]?.includes(dest))
    if(destId)return {route:destId}
   }
  }
  if(direction[text])return cmd(direction[text])
  if(q.length<=60&&(q.startsWith('say ')||/^seed \d+$/.test(q)))return cmd(q)
  if(tokens.length<=2&&text.length<=60&&tokens.every(w=>vocab.has(short(w))))return cmd(text)
  if(!travel&&verbs.has(short(first))&&matches.length===1&&tokens.length>=3&&
     /^(?:rub|read|attack|kill|fight|break|throw|feed|open|unlock|light|wave|find|free|fly|fill|pour|wake|eat|drink)$/.test(first))
    return cmd(first+' '+items[matches[0]].words[0])
  if(/^(?:show|display|check|list|see|look|inspect|examine|describe|search)\b/.test(text))return {options:options.filter(o=>o.kind==='info')}
  // Ground the model in the target of the request. A referenced object
  // rules out unrelated navigation, unless the request is about travel.
  const target=new Set(matches)
  if(hasBottle||/\b(water|liquid|thirst|thirsty|hydrate|hydration|sip)\b/.test(text))target.add(20)
  if(/\b(glow|illumination|brightness|darkness|beam)\b/.test(text))target.add(2)
  if(/\b(hungry|hunger|snack|meal)\b/.test(text))target.add(19)
  const subset=options.filter(o=>{
   if(travel)return o.kind==='move'
   if(target.size&&!target.has(o.object))return false
   if(take)return o.kind==='take'
   if(drop)return o.kind==='drop'
   return o.kind!=='info'
  })
  return {options:subset}
 }
}
