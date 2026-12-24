// Recreate the interpreter for each input, just as the desktop host does on restore.
// A fresh instance resets the C globals. Compile its code only once per page.
import Adventure from './adventure.mjs'
let compiled
async function compile() {
 const url = new URL('./adventure.wasm', import.meta.url)
 if (url.protocol === 'file:') return WebAssembly.compile(await (await import('node:fs/promises')).readFile(url))
 const response = await fetch(url)
 if (!response.ok) throw Error('Adventure engine HTTP ' + response.status)
 return WebAssembly.compile(await response.arrayBuffer())
}

export async function turn(history, visit) {
 if (!Array.isArray(history) || history.length > 5000 ||
     history.some(s => typeof s !== 'string' || !/^[a-z0-9][a-z0-9 '-]{0,60}$/.test(s)))
   throw Error('Invalid command history')
 const code = await (compiled ??= compile().catch(error => { compiled = null; throw error }))
 const input = new TextEncoder().encode(['no', ...history, ''].join('\n'))
 let i = 0, prompts = 0, lines = [], state
 const interpreter = await Adventure({
  instantiateWasm(imports, receive) {
   const instance = new WebAssembly.Instance(code, imports)
   receive(instance, code)
   return instance.exports
  },
  stdin: () => i < input.length ? input[i++] : null,
  print(line) {
   // Discard the interpreter's automatic quit summary on EOF.
   if (prompts === history.length + 2) return
   if (!line.startsWith('@STATE ')) { lines.push(line); return }
   const [loc,turns,score,question,dark,lit,limit,objects,dwarves] = JSON.parse(line.slice(7))
   if(visit && prompts>=2 && state.loc!==loc) visit(state.loc, loc, history[prompts-2])
   state = {loc,turns,score,question,dark,lit,limit,objects:[null,...objects],dwarves,text:lines.join('\n').trim()}
   lines = []
   prompts++
  }
 })
 interpreter.callMain([])
 if (!state) throw Error('Adventure did not start')
 if (prompts < history.length + 2) return {...state,end:true,question:false,text:lines.join('\n').trim()}
 return state
}
