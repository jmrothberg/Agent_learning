export function remember(memory, player, reply) {
  memory.turns ??= []
  memory.turns.push({
    player: player.slice(0, 300),
    reply: reply.slice(0, 400),
  })
  if (memory.turns.length > 100) memory.turns.shift()
  const name = player.match(/\b(?:my name is|call me|i go by)\s+([\p{L}'-]+)/iu)
  if (name) memory.name = name[1]
  if (
    /\b(remember|promise|favorite|love|afraid|secret|my name is|call me)\b/i.test(
      player,
    ) &&
    !player.endsWith('?')
  )
    memory.facts = [...(memory.facts || []), player.slice(0, 180)].slice(-12)
}
export function recall(memory, text) {
  const turns = memory.turns ?? []
  const words = new Set(text.toLowerCase().match(/[\p{L}]{4,}/gu))
  const score = (t) =>
    [...words].filter((w) => t.player.toLowerCase().includes(w)).length
  const older = turns
    .slice(0, -4)
    .filter(score)
    .sort((a, b) => score(b) - score(a))
    .slice(0, 2)
  return {
    playerName: memory.name,
    encounters: memory.encounters,
    witnessed: memory.witnessed,
    relics: memory.relics,
    facts: memory.facts,
    older,
    recent: turns.slice(-4),
  }
}
let who='',until=0
export const actor=()=>performance.now()<until?who:''
export function animateSpeech(role,text){who=role;until=performance.now()+Math.min(9000,1100+text.length*41)}
export const cast={
 bird:{name:'Bird',role:'bird',voice:'A small, bold cave bird. Short, quick phrases, fascinated by bright things. Afraid of the black rod. Will attack the green snake if released beside it.',lines:['Keep that black rod out of sight.','Bring the little wicker cage, and leave the rod behind.']},
 snake:{name:'Snake',role:'snake',voice:'The green serpent guarding the hall. Proud, patient and menacing. Can hear footfalls and fears the little bird.',lines:['Steel is no threat to me. A flutter of wings, though…','Bring the little bird here and release it.']},
 troll:{name:'Troll',role:'troll',voice:'A suspicious toll collector. Loves treasures. Demands payment for the bridge. Never promises permanent passage.',lines:['You can cross for a price.','A treasure for passage. Throw it to me.']},
 dragon:{name:'Dragon',role:'dragon',voice:'An ancient dragon guarding a Persian rug. Dry wit. You scoff at weapons.',lines:['What a fine collection of trinkets you have. Are you brave without them?','Try attacking with your bare hands.']},
 bear:{name:'Bear',role:'bear',voice:'A hungry bear. Think in scents, smells and simple feelings. You distrust strangers until fed.',lines:['Smells like something good back at the well house.','Try feeding me the food.']},
 dwarf:{name:'Dwarf',role:'dwarf',voice:'A wary miner. Knows the local rock and passages. Resents strangers taking treasure.',lines:['Keep away from the edge.','Watch for thrown knives.']},
 guide:{name:'Echo',role:'guide',voice:'A friendly, observant echo. Give concise, grounded advice. Do not invent locations, enemies, events or rules.',lines:[]}
}
