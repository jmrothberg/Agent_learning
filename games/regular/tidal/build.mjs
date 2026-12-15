import {build} from 'esbuild'
import {zipSync} from 'fflate'
import fs from 'node:fs'
import path from 'node:path'
import http from 'node:http'

const read = file => fs.readFileSync(file)
function sourceFiles() {
  const files = Object.create(null)
  const add = file => {
    if (fs.lstatSync(file).isSymbolicLink()) throw Error('Remove symbolic link ' + file)
    files[file] = new Uint8Array(read(file))
  }
  for (const file of ['package.json','package-lock.json','index.html','build.mjs','README.md','NOTICES.txt']) add(file)
  for (const dir of ['src','assets']) {
    if (!fs.existsSync(dir)) continue
    if (fs.lstatSync(dir).isSymbolicLink()) throw Error('Use a local ' + dir + ' directory')
    for (const name of fs.readdirSync(dir,{recursive:true})) {
      if (name.split(path.sep).some(p=>p.startsWith('.'))) continue
      if (/\.(js|mjs|css|json|png|jpg|jpeg|webp|svg|glb|mp3|ogg|wav|mp4|woff2|txt)$/i.test(name))
        add(path.join(dir,name))
    }
  }
  return files
}
async function bundle() {
  const model = fs.existsSync('assets/model.glb') ? JSON.stringify(read('assets/model.glb').toString('base64')) : 'null'
  const result = await build({
    entryPoints:['src/main.js'], bundle:true, write:false, minify:true, format:'iife',
    target:'es2022', legalComments:'inline', nodePaths:[path.join(import.meta.dirname,'node_modules')],
    loader:Object.fromEntries('glb png jpg jpeg webp svg mp3 ogg wav mp4 woff2'.split(' ').map(k=>['.'+k,'dataurl'])),
    define:{ STUDIO_MODEL:model }
  })
  const js = result.outputFiles.find(f=>!f.path.endsWith('.css')).text.replace(/<\/script/gi,'<\\/script')
  const notices = read('NOTICES.txt').toString().replaceAll('--','- -')
  return read('index.html').toString().replace('<!--BUNDLE-->',()=>'<script>'+js+'</script>')+'\n<!--\n'+notices+'\n-->'
}
if (process.argv.includes('--serve')) {
  http.createServer(async (req,res)=>{
    if (req.url!=='/') return res.writeHead(404).end()
    try { const page=await bundle(); res.writeHead(200,{'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'}).end(page) }
    catch (e) {res.writeHead(500,{'Content-Type':'text/plain'}).end(String(e))}
  }).listen(5173,'127.0.0.1',()=>console.log('Open http://127.0.0.1:5173 and refresh after editing.'))
} else {
  const page=await bundle()
  const archive=zipSync(sourceFiles(),{level:6})
  const out=process.env.STUDIO_BUILD_DIR || 'dist'
  fs.mkdirSync(out,{recursive:true})
  fs.writeFileSync(path.join(out,'index.html'),page)
  fs.writeFileSync(path.join(out,'source.zip'),archive)
  console.log('Created index.html and source.zip in '+out)
}
