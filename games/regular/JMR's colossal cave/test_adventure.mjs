// Exercises natural commands and old saves with the actual WebAssembly engine.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {turn} from './site/engine.mjs'
import {bottle,createInterpreter} from './site/intent.mjs'
import {chart} from './site/atlas.mjs'
const read=path=>readFileSync(new URL(path,import.meta.url),'utf8')
const world=JSON.parse(read('site/world.json'))
const lexicon=JSON.parse(read('site/lexicon.json'))
const interpret=createInterpreter({...world,lexicon,title:i=>world.locations[i].key})
const history=[]
let state=await turn([])
const parse=q=>interpret(q,state,[1,3])
async function play(q) {
  const result=parse(q)
  assert(result.command||result.batch,q)
  for(const command of result.batch?.map(o=>o.command)||[result.command]){
    history.push(command)
    state=await turn(history)
  }
}
await play('enter the building')
assert.equal(state.loc,3)
assert.equal(parse('take everything from the table except food').batch.length,3)
assert.equal(parse('take keys and lantern').batch.length,2)
assert(!parse('take everything from the floor').batch)
assert(!parse('take all except unicorns').batch)
assert(!parse('do not take everything').batch)
assert(!parse('take everything on the table in the other room').batch)
await play('take all objects on the table')
assert.equal(state.turns,5)
for(const i of [1,2,19,20])assert.equal(state.objects[i][0],-1)
await play('fill your water bottle')
assert.match(state.text,/already full/)
await play('drink from the bottle')
assert.equal(bottle(state),'empty')
await play('refill my water bottle')
assert.equal(bottle(state),'water')
const choices=parse('i need more liquid in this container').options
assert(choices.some(o=>o.command==='fill bottle'))
assert(!choices.some(o=>o.command==='look'||o.kind==='move'))
await play('drop everything except the lamp and keys')
assert.equal(state.objects[20][0],3)
assert.equal(state.objects[2][0],-1)
await play('turn the lantern on')
for(const cmd of ['leave the building','follow the stream','follow the water','walk to the grate','climb down through the grate'])await play(cmd)
assert.equal(state.loc,8,'The original lock must block the player')
for(const cmd of ['unlock the grate with the keys','go through the grate','west','west','west','west'])await play(cmd)
assert.equal(state.loc,13)
const passages=[]
await turn(history,(...args)=>passages.push(args))
const map=chart(world.locations,[1],passages)
assert.equal(map.nodes.size,10)
assert(!map.nodes.has(14))
const home=map.path(13,3)
assert.equal(home.length,9)
for(const step of home){
  await play(step.cmd)
  assert.equal(state.loc,step.to)
}
const solution=read('engine/endgame428.log').split('\n')
  .filter(x=>x.trim()&&!x.startsWith('#')).slice(1).map(x=>x.trim().toLowerCase())
const restored=[]
const end=await turn(solution,(...args)=>restored.push(args))
assert.match(end.text,/428 out of a possible 430/)
assert.equal(chart(world.locations,[1],restored).nodes.size,95)
console.log('Passed actions, inventory, gates, map recovery, return trip and 430-point edition walkthrough.')
