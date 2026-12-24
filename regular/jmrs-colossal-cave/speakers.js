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
    /\b(remember|promise|favou?rite|love|afraid|secret|my name is|call me|i like|i collect|i grew up|my home|i come from)\b/i.test(
      player,
    ) &&
    !player.endsWith('?') && !/^(?:do you|what|who|why|where|when|can you recall)\b/i.test(player)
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
let activeVoice='',who='',until=0
export function voiceActor(role){activeVoice=role;until=0}
export const actor=()=>activeVoice||(performance.now()<until?who:'')
export function animateSpeech(role,text){who=role;until=performance.now()+Math.min(9000,1100+text.length*41)}
export function memoryAnswer(memory, text) {
  if (/^(?:what (?:else )?(?:do you (?:remember|know) about me|did i (?:tell|promise) you)|remind me what i said)/i.test(text)) {
    const fact=memory.facts?.at(-1)
    if (fact) return 'You told me, “'+fact.replace(/[.!]+$/, '')+'.”'
    return memory.name ? 'You told me to call you '+memory.name+'.' : 'We have only just met. What should I remember?'
  }
  const question=text.match(/(?:what(?:'s| is| was)|remember) my favou?rite ([a-z ]+?)(?:[?.!]|$)/i)
  if (question) {
    const key=question[1].trim().toLowerCase()
    for (const fact of [...(memory.facts||[])].reverse()) {
      const match=fact.match(/my favou?rite ([a-z ]+?) is ([^.!?]+)/i)
      if (match && match[1].toLowerCase()===key) return 'You said your favorite '+key+' is '+match[2]+'.'
    }
    return 'I don’t recall you telling me that.'
  }
}
export const cast={
 bird:{name:'Bird',role:'bird',voice:'A small, bold cave bird. Short, quick phrases, fascinated by bright things. Afraid of the black rod. Will attack the green snake if released beside it.',lines:['Keep that black rod out of sight.','Bring the little wicker cage, and leave the rod behind.']},
 snake:{name:'Snake',role:'snake',voice:'The green serpent guarding the hall. Proud, patient and menacing. Can hear footfalls and fears the little bird.',lines:['Steel is no threat to me. A flutter of wings, though…','Bring the little bird here and release it.']},
 troll:{name:'Troll',role:'troll',voice:'A suspicious toll collector. Loves treasures. Demands payment for the bridge. Never promises permanent passage.',lines:['You can cross for a price.','A treasure for passage. Throw it to me.']},
 dragon:{name:'Dragon',role:'dragon',voice:'An ancient dragon guarding a Persian rug. Dry wit. You scoff at weapons.',lines:['What a fine collection of trinkets you have. Are you brave without them?','Try attacking with your bare hands.']},
 bear:{name:'Bear',role:'bear',voice:'A hungry bear. Think in scents, smells and simple feelings. You distrust strangers until fed.',lines:['Smells like something good back at the well house.','Try feeding me the food.']},
 dwarf:{name:'Dwarf',role:'dwarf',voice:'A wary miner. Knows the local rock and passages. Resents strangers taking treasure.',lines:['Keep away from the edge.','Watch for thrown knives.']},
 guide:{name:'Echo',role:'guide',voice:'You are Echo, a voice made of the sounds that linger in the cave. Curious and warm. You notice water, footsteps and voices. Do not give hints unless asked.',lines:[]}
}
