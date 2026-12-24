import {createInterpreter, bottle, travelWord, tableSlot} from './intent.mjs'
import {chart,drawMap,drawHelp} from './atlas.mjs'
import {listen,stopListening} from './voice/mic.mjs?v=3'
import {say,silence,narrating,useAudio} from './voice/output.mjs'
import {creature,texture as skin} from './sculpt.mjs'
import {remember,recall,memoryAnswer,cast,actor,animateSpeech} from './speakers.js'
import * as T from './three.module.min.js'
import config from './browser_ai/settings.mjs'
import {GameAI} from './browser_ai/game_ai.mjs?v=atlas1'
const $=id=>document.getElementById(id), canvas=$('scene'),PI=Math.PI,tau=2*PI,{cos,sin,hypot,abs,min,max,floor}=Math
const clamp=(v,a,b)=>max(a,min(b,v)),V=(...a)=>new T.Vector3(...a)
const renderer=new T.WebGLRenderer({canvas,antialias:true,powerPreference:'high-performance'})
renderer.outputColorSpace=T.SRGBColorSpace
renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap
renderer.shadowMap.autoUpdate=false
const world=new T.Scene(),cam=new T.PerspectiveCamera(70,1,.045,145)
world.add(cam)
cam.rotation.order='YXZ'
function resize(){cam.aspect=innerWidth/innerHeight;cam.updateProjectionMatrix();renderer.setPixelRatio(min(devicePixelRatio,1.65));renderer.setSize(innerWidth,innerHeight,false)}
onresize=resize;resize()
const load=async path=>(await fetch(path)).json()
const [{items,locations},forge,lexicon]=await Promise.all([load('world.json'),load('forge.json'),load('lexicon.json')])
const geom={},mats={}
for(const [name,[v,faces]] of Object.entries(forge)){
 let p=[],c=[]
 for(const [i,j,k,col] of faces){
  let color=new T.Color('#'+col)
  for(let n of [i,j,k]){p.push(...v[n]);c.push(...color.toArray())}
 }
 let g=geom[name]=new T.BufferGeometry()
 g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('color',new T.Float32BufferAttribute(c,3));g.computeVertexNormals()
}
let seed=171
function rnd(){seed=seed*16807%2147483647;return seed/2147483647}
const choice=a=>a[floor(rnd()*a.length)]
function texture(radial){
 let e=document.createElement('canvas');e.width=e.height=512
 let ctx=e.getContext('2d')
 if(radial){let g=ctx.createRadialGradient(256,256,0,256,256,256);g.addColorStop(0,'white');g.addColorStop(.35,'#ffffff6a');g.addColorStop(1,'#ffffff00');ctx.fillStyle=g;ctx.fillRect(0,0,512,512)}
 else{ctx.fillStyle='#aaa';ctx.fillRect(0,0,512,512)
 for(let n of [8,16,32,64,128,256,512]){
  let f=document.createElement('canvas');f.width=f.height=n;let b=f.getContext('2d'),image=b.createImageData(n,n)
  for(let i=0;i<image.data.length;i+=4){image.data[i]=image.data[i+1]=image.data[i+2]=floor(rnd()*255);image.data[i+3]=255}
  b.putImageData(image,0,0);ctx.globalAlpha=.22;ctx.drawImage(f,0,0,512,512)
 }}
 let tex=new T.CanvasTexture(e);tex.wrapS=tex.wrapT=T.RepeatWrapping;return tex
}
const noise=texture(false),soft=texture(true)
function mat(col){
 if(col?.isMaterial)return col
 if(!mats[col]){
  let m=mats[col]=new T.MeshStandardMaterial({color:col==='mesh'?0xffffff:col,vertexColors:col==='mesh',roughness:.86,flatShading:true,side:T.DoubleSide})
  const isStone=[0x48515b,0x686154,0x474446,0x556069,0x323a43,0x574e4b,0x615957].includes(col)
  m.customProgramCacheKey=()=>isStone?'rock':'plain'
  m.onBeforeCompile=s=>{
   s.uniforms.grain={value:noise};s.uniforms.rock={value:skin(col===0x574e4b?'floor':'stone')}
   s.vertexShader='varying vec3 xyz;\n'+s.vertexShader.replace('#include <project_vertex>','vec4 point=vec4(transformed,1.);\n#ifdef USE_INSTANCING\n point=instanceMatrix*point;\n#endif\nxyz=(modelMatrix*point).xyz;\n#include <project_vertex>')
   s.fragmentShader='varying vec3 xyz; uniform sampler2D rock; uniform sampler2D grain;\n'+s.fragmentShader.replace('#include <color_fragment>','#include <color_fragment>\nvec2 uv0=xyz.xz+xyz.y*vec2(.41,.86);float n=texture2D(grain,uv0*.084).r;float n2=texture2D(grain,uv0*.67).r;diffuseColor.rgb*=clamp(1.+(n-.5)*1.75+(n2-.5)*1.35,.36,1.65);'+(isStone?'diffuseColor.rgb*=0.6+texture2D(rock,uv0*.139).rgb*3.8;':''))
  }
 }
 return mats[col]
}
const glow=c=>mats['g'+c]??=new T.MeshBasicMaterial({color:c})
Object.assign(geom,{box:new T.BoxGeometry(),spike:new T.ConeGeometry(1,1,7),gem:new T.OctahedronGeometry(),round:new T.IcosahedronGeometry(1,1),pole:new T.CylinderGeometry(1,1,1,12)})
function add(parent,kind,col,x,y,z,w=1,h=w,d=w,ry=0){
 const m=new T.Mesh(geom[kind],mat(col));m.position.set(x,y,z);m.scale.set(w,h,d);m.rotation.y=ry;m.castShadow=m.receiveShadow=true;parent.add(m);return m
}
function light(parent,color,intensity,range,x,y,z){
 let l=new T.PointLight(color,intensity,range,1.65);l.position.set(x,y,z);parent.add(l);return l
}
function halo(parent,c,x,y,z,r,opacity=.45){
 const m=new T.Sprite(new T.SpriteMaterial({color:c,map:soft,blending:T.AdditiveBlending,transparent:true,opacity,depthWrite:false}))
 m.position.set(x,y,z);m.scale.setScalar(r);parent.add(m);return m
}
let scene,props,frames=[],targets=[],obstacles=[],paths=[],outdoors,roomID,water,fire,particles
let batches,stamp=new T.Object3D()
function put(k,c,x,y,z,w=1,h=w,d=w,ry=0,rx=0,rz=0){
 let g=geom[k],m=mat(c),key=g.id+':'+m.id
 stamp.position.set(x,y,z);stamp.scale.set(w,h,d);stamp.rotation.set(rx,ry,rz);stamp.updateMatrix()
 ;(batches[key]??={g,m,ms:[]}).ms.push(stamp.matrix.clone())
}
function flush(){
 for(const {g,m,ms} of Object.values(batches)){
  let obj=new T.InstancedMesh(g,m,ms.length);ms.forEach((a,i)=>obj.setMatrixAt(i,a))
  obj.castShadow=obj.receiveShadow=true;scene.add(obj)
 }
 batches={}
}
function remove(g){
 if(!g)return
 g.removeFromParent();g.traverse(o=>{if(o.isInstancedMesh)o.dispose();if(o.isSprite)o.material.dispose();if(o.userData.private){o.geometry.dispose();if(o.material.map&&o.material.map!==soft)o.material.map.dispose();o.material.dispose()}})
}
const sun=new T.DirectionalLight(0xffdd9d,3.15),hemi=new T.HemisphereLight(0xddebff,0x8d775e,1.65)
world.add(sun,sun.target,hemi);sun.castShadow=true;sun.shadow.mapSize.set(2048,2048)
Object.assign(sun.shadow.camera,{left:-36,right:36,bottom:-36,top:36,near:1,far:120});sun.shadow.camera.updateProjectionMatrix();sun.shadow.normalBias=.036;sun.shadow.bias=-.00025
const lampLight=light(cam,0xffb55d,0,17,.12,.1,-.42)
const lantern=new T.Group();cam.add(lantern);lantern.position.set(.31,-.34,-.61);lantern.scale.setScalar(.29)
add(lantern,'lamp','mesh',0,0,0);add(lantern,'pole',glow(0xffef99),0,.41,0,.151,.365,.151);halo(lantern,0xff9327,0,.4,.19,1.4,.65)
const sky=new T.Mesh(new T.SphereGeometry(117,32,16),new T.ShaderMaterial({side:T.BackSide,depthWrite:false,uniforms:{grain:{value:noise}},vertexShader:'varying vec3 a;void main(){a=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:`
varying vec3 a;uniform sampler2D grain;
void main(){vec3 v=normalize(a);float u=max(0.,v.y);vec3 c=mix(vec3(1.,.79,.51),vec3(.07,.36,.63),smoothstep(-.04,.64,u));float cloud=texture2D(grain,.19*v.xz/max(.05,u)).r;c=mix(c,vec3(1.,.91,.73),smoothstep(.49,.69,cloud)*smoothstep(0.,.2,u)*.77);float s=max(0.,dot(v,normalize(vec3(.67,.38,-1.))));gl_FragColor=vec4(c+vec3(1.,.65,.19)*(pow(s,55.)*.8+pow(s,2800.)*3.),1.);
#include <colorspace_fragment>
}`}))
world.add(sky)
function river(parent,x,y,z,w,d,cave=false){
 const mesh=new T.Mesh(new T.PlaneGeometry(w,d,80,30),new T.ShaderMaterial({uniforms:{time:{value:0},grain:{value:noise},deep:{value:new T.Color(cave?0x0c3345:0x167777)}},vertexShader:`
 varying vec2 v; uniform float time;
 void main(){v=position.xy;vec3 p=position;p.z+=.021*sin(v.x*4.+time*3.)+.018*cos(v.y*6.+time*2.);gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);}`,fragmentShader:`
 varying vec2 v;uniform sampler2D grain;uniform vec3 deep;uniform float time;
 void main(){vec2 a=v*vec2(.031,.115);float n=texture2D(grain,a-vec2(time*.07,.01)).r;float t=texture2D(grain,a*1.7+vec2(-time*.04,.17)+n*.12).r;vec3 c=mix(deep,vec3(.26,.65,.67),smoothstep(.32,.72,n)*.72)+vec3(1.,.91,.64)*smoothstep(.65,.73,t);gl_FragColor=vec4(c,1.);
 #include <colorspace_fragment>
 }`}))
 mesh.userData.private=true;mesh.rotation.x=-PI/2;mesh.position.set(x,y,z);parent.add(mesh);frames.push(t=>mesh.material.uniforms.time.value=t)
}
function motes(count,r,h,c){
 const geo=new T.BufferGeometry(),a=[]
 for(let i=0;i<count;i++)a.push((rnd()-.5)*r,rnd()*h,(rnd()-.5)*r)
 geo.setAttribute('position',new T.Float32BufferAttribute(a,3))
 let m=new T.Points(geo,new T.PointsMaterial({map:soft,size:.12,color:c,transparent:true,opacity:.87,blending:T.AdditiveBlending,depthWrite:false}))
 m.userData.private=true;scene.add(m);frames.push(t=>{m.rotation.y=t*.012;m.position.y=.36*sin(t*.65)})
}
function tree(x,z,s){
 put('fir','mesh',x,-.35,z,s,s*(.93+rnd()*.5),s,rnd()*tau)
 obstacles.push([x,z,.27*s+.27])
}
function meadow(x,z,r,count){
 for(let i=0;i<count;i++){
  const X=x+(rnd()-.5)*r,Z=z+(rnd()-.5)*r
  if(abs(X)<3.3||abs(Z)<2.7||abs(Z+4.5)<1.9&&X>0||abs(X)<5&&Z<0)continue
  const h=.18+rnd()*.43
  for(let j=0;j<5;j++)put('spike',choice([0x759434,0x54732e,0x9eae39]),X+rnd()*.5,h*.35,Z+rnd()*.5,.053,h,.048,j,.17,rnd()-.5)
  if(i%3===1)put('round',choice([0xffcc43,0xffe7be,0xbe91ff]),X,h*.86,Z,.083,.069,.082)
 }
}
function cabin(){
 add(scene,'house','mesh',0,0,-7)
 add(scene,'table','mesh',0,0,-11)
 for(let s of [-1,1]){
  light(scene,0xffa444,8,5,s*2.84,2,-6.48);halo(scene,0xff9225,s*2.8,2,-6.45,3.3,.38)
  put('box',glow(0xffcf76),s*2.86,2.11,-6.78,1.47,1.72,.03)
 }
 fire=light(scene,0xffa757,30,9,0,2.6,-10)
 put('lamp','mesh',0,2.7,-10,.7);halo(scene,0xffa632,0,2.97,-10,1.4)
 put('box',0x41302a,0,4.74,-10.5,9,.28,7)
 for(let i=0;i<14;i++){
  let a=i*tau/14
  put('stone',0x7e8072,2.95+cos(a),.2,-12.4+sin(a),.38,.55,.38,a)
 }
 river(scene,2.95,.36,-12.4,1.8,1.8)
 for(let i=0;i<60;i++){
  let x=(i%2===0?1:-1)*(1.6+rnd()*3.6),z=-6.38+rnd()*.9
  put('round',choice([0x3e6325,0x587f37,0x818e31]),x,.22,z,.42,.27+rnd()*.6,.4)
 }
 for(let x of [-2.2,2.2])for(let i=0;i<5;i++){
  let z=3+i*2;put('pole',0x765036,x,.52,z,.092,1.16,.092)
  if(i<4)for(let h of [.46,.95])put('box',0x9b6a41,x,h,z+1,.084,.12,2.06)
 }
 for(let j=0;j<20;j++)put('box',choice([0x97633a,0x895331,0xb17d51]),0,.072,-5.96+j*.20,3.96,.13,.192)
}
function surface(){
 seed=9382
 world.background=new T.Color(0xf9d199);world.fog=new T.FogExp2(0xf6cd93,.024)
 hemi.color.set(0xd4ebff);hemi.groundColor.set(0x9a7350);hemi.intensity=1.45
 sun.position.set(33,43,-26);sun.target.position.set(13,0,0);sun.intensity=3.4
 const land=new T.PlaneGeometry(180,180,145,145);land.rotateX(-PI/2)
 const v=land.attributes.position,colors=[]
 for(let i=0;i<v.count;i++){
  let x=v.getX(i),z=v.getZ(i),side=abs(z),d=min(hypot(x,z),hypot(x-clamp(x,0,55),z),hypot(x,z-clamp(z,-12,31)))
  let y=(sin(x*.25)+cos(z*.48)+sin(z*.14+x*.18)*1.4+1.2)*clamp((d-7)/13,0,1)
  if(x>1&&x<49&&abs(z+4.25)<1.65)y=-.22
  v.setY(i,y-.04)
  let c=new T.Color(d<2.3+rnd()*.6?0xae8050:d<3.4?0x9b923f:choice([0x526c30,0x728238,0x586f27]))
  colors.push(...c.toArray())
 }
 land.computeVertexNormals();land.setAttribute('color',new T.Float32BufferAttribute(colors,3))
 let floorObj=new T.Mesh(land,mat('mesh'));floorObj.receiveShadow=true;scene.add(floorObj)
 river(scene,23,.028,-4.25,47,3.45)
 for(let j=0;j<260;j++){
  let x=1+rnd()*46,r=.08+rnd()**2*.59
  put('stone',choice([0x746455,0x8b8670,0x635d58]),x,.01,-4.25+(j%2?1:-1)*(1.47+rnd()*.42),r,r*.76,r*.92,x)
 }
 for(let i=0;i<88;i++){
  let a=tau*i/88,r=64+rnd()*22,h=23+rnd()*46
  put('spike',choice([0x526671,0x666866,0x404e5e]),sin(a)*r+12,h*.36-6,cos(a)*r,10+rnd()*16,h,19,a,.1)
 }
 for(let i=0;i<205;i++){
  let x=rnd()*102-29,z=rnd()*88-43
  if(abs(x)<8||abs(z)<6||z<0&&z>-11&&x>0&&x<50)continue
  tree(x,z,.7+rnd()*1.73)
 }
 for(let i=0;i<28;i++){
  let x=4+rnd()*59,z=i%2?7+rnd()*6:-11-rnd()*6
  tree(x,z,1+rnd()*.73)
 }
 for(let x of [-8.2,8.5,-10,10])tree(x,-8-rnd()*3,.95+rnd()*.34)
 for(let i=0;i<540;i++){
  let x=rnd()*62-5,z=rnd()*8-3
  let s=rnd()**2*.14+.025;put('stone',choice([0x6d5741,0xbaa078,0x94704d]),x,-.028,z,s,s*.52,s*.87,x)
 }
 meadow(15,0,34,1250);meadow(46,0,31,980);meadow(0,16,26,560)
 cabin()
 for(let i=0;i<24;i++){
  let a=i*tau/24;put('stone',0x5d5651,54+cos(a)*3.1,-.19,sin(a)*3.1,.68,.52,.64,a)
 }
 put('box',0x1c1919,54,.018,0,2.62,.04,2.62)
 put('box',0x362c22,36,.014,-2.4,2.95,.04,.48)
 motes(460,52,6,0xffed95)
}
const names=['','End of the Road','Hilltop','The Well House','Stream Valley','End of the Forest Road','Cliff Edge','Slit in the Streambed','The Depression','Beneath the Grate','Cobble Crawl','Debris Room','Awkward Canyon','Bird Chamber','Top of the Pit','Hall of Mists','The Crack','East Bank of the Fissure','Gold Room','Hall of the Mountain King']
const title=i=>names[i]||({EASTBANK:'East Bank',WESTBANK:'West Bank',SOUTHSIDE:'South Side Chamber',WESTSIDE:'West Side Chamber',SWCHASM:'Southwest Chasm',NECHASM:'Northeast Chasm',FLOORHOLE:'Hole in the Floor',PLOVER:'Plover Room',GIANTROOM:'Giant Room',BARRENROOM:'Barren Room',SOFTROOM:'Soft Room',MIRRORCANYON:'Mirror Canyon',WITTSEND:'Witt’s End',SHELLROOM:'Shell Room',Y2:'Y2',DARKROOM:'Dark Room',RESNORTH:'North Shore',MISTWEST:'West End of the Hall of Mists',PITBRINK:'Brink of the Pit',STOREROOM:'Store Room',BREATHTAKING:'Volcano Overlook'})[locations[i]?.key]||(/^SECRET/.test(locations[i]?.key)?'Secret Canyon':/^ALIKE/.test(locations[i]?.key)?'Twisty Little Passages':/^FOREST/.test(locations[i]?.key)?'Deep Forest':'')||locations[i]?.key.toLowerCase().replace(/\d+/g,' $&').replace(/^./,c=>c.toUpperCase())||'Uncharted passage'
const interpret=createInterpreter({items,locations,lexicon,title})
let passages=[],routeGoal=null,proposed=null
const xy={1:[0,0],2:[0,16],3:[0,-10],4:[18,0],5:[0,32],7:[36,0],8:[54,0]}
const compass=['E','SE','S','SW','W','NW','N','NE'],dirs=['east','se','south','sw','west','nw','north','ne']
const dir=a=>[sin(a),-cos(a)]
function exits(id){
 const candidates=locations[id].exits,out=[],used=new Set()
 for(let [vs,to] of candidates){
  if(to===id||!vs.length||vs.some(v=>['xyzzy','plugh','plove','jump'].includes(v)))continue
  if(id>=9&&id<=14&&to!==id+1&&to!==id-1)continue
  if(id===15&&to===22||id===17&&to===21||id===8&&to===9)continue
  if(id===19&&to===32)continue
  let v=vs.find(x=>dirs.includes(x))||vs[0]
  if(xy[id]&&(!vs.some(x=>dirs.includes(x))&&!(id===8&&to===9)))continue
  if(!v||used.has(v)||out.some(p=>p.to===to&&to>0))continue
  let i=dirs.indexOf(v)
  if(id>=9&&id<=14){i=to>id?4:0;if(id===9&&to===8)v='up';if(id===14&&to===15)v='down'}
  if(id===15&&to===14)v='up'
  if(id===17&&to===27)v='over'
  if(i<0)i=['out','upwar','u','hall'].includes(v)?0:4
  if(out.length===8)break
  while(out.some(p=>p.i===i))i=(i+1)%8
  used.add(v);out.push({i,to,cmd:v,a:i*PI/4})
 }
 return out
}
const rockColors=[0x48515b,0x686154,0x474446,0x556069,0x323a43]
function carving(label,x,y,z,w,h,yaw=PI){
 const c=document.createElement('canvas');c.width=1024;c.height=256
 const ctx=c.getContext('2d');ctx.textAlign='center';ctx.fillStyle='#ffe5aa';ctx.font='italic bold 105px Georgia';ctx.fillText(label,512,163,970)
 const tex=new T.CanvasTexture(c);tex.colorSpace=T.SRGBColorSpace
 const sign=new T.Mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map:tex,transparent:true,depthWrite:false}))
 sign.userData.private=true;sign.position.set(x,y,z);sign.rotation.y=yaw;scene.add(sign)
}
// The room descriptions determine the geological features. Collision and
// exits stay independent of decoration so the original travel rules win.
function geology(id,r){
 const key=locations[id].key, desc=(locations[id].desc||'').toLowerCase()
 const heat=/WARMWALLS|BREATHTAKING|FIRE/.test(key)||/hot rock|volcano|lava/.test(desc)
 const wet=/FALL|RESER|SEWER/.test(key)||/stream|waterfall|water pours|reservoir/.test(desc)
 const maze=/ALIKE|MAZEEND|DIFFERENT/.test(key)
 const moss=/PLANT|SOFTROOM|PLOVER|GIANTROOM/.test(key)||/moss|vegetation|ferns/.test(desc)
 const masonry=/ORIENTAL|GIANTROOM|ANTEROOM|STOREROOM|ARCHED|IMMENSE|MIRROR/.test(key)
 const chasm=/CHASM|PIT|FISSURE|BRINK/.test(key)
 if(id>19){
  const theme=heat?0xff4c11:wet?0x31cbff:moss?0x7eff74:masonry?0xffbe52:maze?0x957298:chasm?0x7994f6:[0x4baeca,0xb0e5ca,0xcd82da,0xffab58][id%4]
  world.fog.color.lerp(new T.Color(theme),.07)
  light(scene,theme,33,11,0,4,0)
  if(maze){
   for(let {a} of paths){
    let [x,z]=dir(a)
    for(let j=0;j<5;j++)for(let side of [-1,1])put('stone',0x474446,x*(3+j)+z*2.55*side,1.3,z*(3+j)-x*2.55*side,.88,3,1.2,a)
   }
  }
  if(wet||heat){
   river(scene,0,.018,-1.95,11,heat?1.32:4,true)
   if(heat)frames.push(()=>scene.children.find(o=>o.material?.uniforms?.deep)?.material.uniforms.deep.value.set(0xff3804))
   for(let i=0;i<(wet?82:32);i++){
    let x=-3.9+rnd()*1.33,z=-2.65+rnd()*.75
    let m=add(scene,'box',glow(heat?0xffae24:choice([0x4b939e,0xaeedff,0x8abcc6])),x,rnd()*7,z,.035,.3+rnd(),.034)
    m.castShadow=false
    frames.push(t=>{m.position.y=((i*.73+t*4)%7)*(heat?1:-1)+(heat?0:7)})
   }
   halo(scene,theme,-3.5,.53,-2.25,4)
  }
  if(moss){
   for(let j=0;j<90;j++){
    let a=rnd()*tau,x=cos(a)*r*.66,z=sin(a)*r*.66
    put('stone',0x316341,x,.03,z,.57,.35,.7,j)
    for(let h=0;h<3;h++)put('spike',choice([0x237458,0x6a9634,0x437d42]),x,.42,z,.16,rnd()*2,.105,j,rnd(),rnd()-.5)
   }
  }
  if(masonry){
   for(let {a} of paths){
    let [x,z]=dir(a)
    for(let side of [-1,1]){
     let X=x*4.61+z*1.91*side,Z=z*4.61-x*1.91*side
     put('pole',0x696365,X,2.5,Z,.48,5,.48)
     for(let h of [.36,3.6,4.18])put('box',0xb5985f,X,h,Z,1.17,.28,1.17,a)
    }
    put('box',0x685449,x*4.61,4.54,z*4.61,5.45,.77,1.44,a)
   }
  }
  if(chasm){
   put('box',glow(0x010307),0,.028,0,12,.082,5.4)
   for(let j=0;j<17;j++)put('box',0x594335,0,.12,j*.36-2.88,1.75,.18,.34,0,0,.06*sin(j))
   for(let i of [-1,1])for(let j of [-1,1])put('pole',0x866b46,i*.83,.63,j*2.93,.11,1.37,.11)
  }
 }
}

function landmarks(id,r){
 geology(id,r)
 if(id===10||id===12){
  for(let s of [-1,1])for(let j=-9;j<=9;j++){
   let x=s*((id===10?2.75:2.1)+.3*sin(j))
   put('stone',choice(rockColors),x,1,j,1.15,id===10?2.1:6,1.55,0,.3,.13*s)
   if(id===10)put('stone',0x49464b,0,3.58,j,3.9,1.6,1.66,0)
  }
 }
 if(id===11){
  put('box',0x6c5040,2.94,1.43,3.7,3.7,3.3,1,-.74)
  carving('XYZZY',3.37,1.67,3.19,3.3,.96,PI-.74)
  for(let i=0;i<20;i++)put('box',choice([0x8b5e43,0x5b3726]),(rnd()-.5)*3-2.8,.2+rnd()*.4,rnd()*4,.16,.18,1+rnd()*2,rnd()*3,rnd(),rnd())
 }
 if(id===13){
  for(let i=0;i<97;i++){
   let a=tau*i/97,x=sin(a)*5.54
   if(abs(x)<2)continue
   let h=2+rnd()*8
   put('pole',choice([0xc75825,0xeb953b,0xae411f,0x9e4524]),x,h*.5,cos(a)*5.63,.24,h,.29,a,.035)
   put('spike',0xd77432,x*.92,.91,cos(a)*5.13,.44,2.1+rnd()*2,.42,a)
  }
  for(let k=0;k<34;k++){
   let x=(rnd()-.5)*2+3.15,z=rnd()*4-2,h=rnd()*.64
   put('pole',0xd4a76a,x,h/2,z,.03,h,.03)
   put('round',glow(0xff8c38),x,h,z,.125,.046,.125)
  }
 }
 if([14,15,17,27,32,35].includes(id)){
  let pit=id===14
  for(let i=0;i<23;i++){
   let x=(rnd()-.5)*r*1.7,z=(rnd()-.5)*r*1.7
   const f=halo(scene,0xb6e3f4,x,.24,z,3+rnd()*4,.12)
   frames.push(t=>{f.position.set(x+sin(t*.34+i),.46+.37*sin(t*.44+i),z);f.scale.y=1+sin(t*.46+i)*.37})
  }
  if(pit||id===17||id===27){
   put('box',glow(0x030812),0,.05,2.7,pit?5.3:12,.11,3.2)
   for(let j=0;j<12;j++)put('box',0x615957,0,.16+j*.035,1.12+j*.28,2,.14,.27)
   for(let s of [-1,1])for(let j=0;j<6;j++)put('stone',0x565b66,s*1.9,.14,1+j*.55,.7,.6,.49,j)
  }
 }
 if(id===15){
  for(let s of [-1,1])for(let j=-2;j<=2;j++)if(j!==0){
   let x=s*4.1;put('pole',0x486479,x,5,j*3,.51,11,.51)
   for(let h of [.5,1,7])put('pole',0x79998e,x,h,j*3,.78,.32,.78)
  }
 }
 if(id===18){put('box',0x422e20,0,1.67,4.51,4.3,1,.15);carving("You won’t get it up the steps",0,1.67,4.39,4.1,1)}
 if(id===19){
  for(let x of [-4,4]){
   put('box',0x831728,x,4.2,5.82,1.86,6,.1)
   for(let i of [-1,1])put('box',0xdfaa45,x+i*.83,4.2,5.69,.072,6,.11)
   put('gem',0xffcc66,x,4,5.66,.55,1.13,.083)
  }
  for(let i=0;i<6;i++)put('box',0x53647a,0,i*.104,3.9+i*.38,6.3,.14,.41)
 }
 if(id===33)carving('Y2',0,1.35,3,2,.7)
}
function caverns(id){
 seed=id*2023
 let forest=locations[id].key.startsWith('FOREST')||id===6
 let ice=id%4===0,large=[15,19,33].includes(id),r=large?10:7
 paths=exits(id)
 scene.userData.radius=r
 hemi.color.set(forest?0xabdab9:0x8198bb);hemi.groundColor.set(forest?0x795434:0x483440);hemi.intensity=forest?1.4:.58
 sun.intensity=forest?2.6:0
 world.fog=new T.FogExp2(forest?0x728878:0x091523,forest?.066:.076)
 world.background=new T.Color(world.fog.color)
 put('box',forest?0x566a28:0x574e4b,0,-.27,0,55,.5,id>=9&&id<=15?18:55)
 if(!forest)landmarks(id,r)
 else{
  meadow(0,0,25,700)
  for(let i=0;i<60;i++){let a=tau*i/60;tree(21*sin(a),21*cos(a),1.2+rnd());put('spike',0x65817a,29*sin(a),2,29*cos(a),9,26+rnd()*18,9)}
 }
 if(!forest)put('box',0x253344,0,large?12:7.9,0,53,1,53)
 for(let i=0;i<100;i++){
  let a=i*tau/100,x=r*sin(a),z=-r*cos(a)
  if(paths.some(p=>cos(p.a-a)>.8&&abs(sin(p.a-a))*r<2.35))continue
  if(forest){if(i%4===0){tree(x,z,.56+rnd()*.48);tree(x*1.76,z*1.76,1+rnd())}continue}
  for(let j=0;j<3;j++){
   let s=rnd()+.68
   put('stone',choice(rockColors),x*(1+rnd()*.13),j*3.65,z*(1+rnd()*.13),s,3+rnd()*3,s*1.18,a,rnd()*.25)
  }
  if(i%2===0){
   let h=.4+rnd()*2.4
   put('spike',0x716250,x*.77,h*.34,z*.77,.19+rnd()*.46,h,.32,a)
  }
 }
 for(let j=0;j<165&&!forest;j++){
  let a=rnd()*tau,d=rnd()*r,h=rnd()**2*3.2+.35
  put('spike',choice(rockColors),d*sin(a), (large?11.5:7.3)-h*.4,d*cos(a),h*.23,h,h*.24,a,PI)
 }
 for(let j=0;j<175;j++){
  let a=rnd()*tau,d=rnd()*r,s=.06+rnd()**3*.32
  put('stone',choice(rockColors),d*sin(a),-.055,d*cos(a),s,s*.59,s*.9,a)
 }
 for(let {a,i} of paths){
  let [x,z]=dir(a)
  if(forest)continue
  const linked=id>=9&&id<=15&&paths.some(p=>p.i===i&&p.to>=9&&p.to<=15)
  for(let j=0;j<(linked?2:8);j++){
   let d=r+j*1.44
   for(let s of [-1,1])put('stone',choice(rockColors),x*d+z*2.54*s,1.3,z*d-x*2.54*s,1.18,3.9,1.5,a)
   put('stone',choice(rockColors),x*d,4.88+rnd(),z*d,3.6,2.3,1.9,a)
  }
  if(!linked)put('box',0x071320,x*(r+10),2,z*(r+10),5,5,1,a)
  let color=id===13?0xff7329:i===4?0xff9851:0x69d5fe
  light(scene,color,19,9,x*(r+1),1.9,z*(r+1))
  halo(scene,color,x*(r+1.9),1.96,z*(r+1.9),4,.25)
 }
 if(!forest){
  for(let s of [-1,1]){
   let x=s*r*.54,z=(id%2?1:-1)*r*.49,c=id===13?0xff7422:id===19?0xffab40:ice?0x62ffd0:s>0?0x50cdfa:0xb794fe
   for(let j=0;j<([10,11,12,13,19].includes(id)?0:14);j++){
    let h=.48+rnd()**3*2.1
    put('gem',j===2?glow(c):c,x+rnd()-.5,h*.36,z+rnd()-.5,.12+h*.08,h*.66,.23,j,.35-rnd()*.7,rnd()-.5)
   }
   light(scene,c,14,8,x,1.8,z);halo(scene,c,x,1.3,z,3.3,.52)
  }
  if(large||id===10||id===17||id===27)river(scene,0,.012,-2.6,r*1.42,1.8,true)
  if(id===19)for(let s of [-1,1])for(let j=-1;j<=1;j++){
   let x=s*5,z=4*j;put('pole',0x626773,x,5,z,.66,11,.66)
   for(let h of [.3,1.1,8.6,9])put('pole',0xb69359,x,h,z,.92,.21,.92)
  }
  if(id===9){put('grate','mesh',0,4.6,-2);light(scene,0xbbedff,40,11,0,4,-2)}
 }
 motes(135,16,6,0xa9f1ff)
}
let state=null,started=false,locked=false,playing=false,yaw=0,pitch=0,px=0,pz=2,vx=0,vz=0,walk=0,t=0
let historyList=[],journal=[],trail=[],held={},lastAction=0,lit=false,muted=false
let ai=new GameAI();const lampOn=()=>state.lit===1&&[-1,state.loc].includes(state.objects[2][0])
const present=i=>state.objects[i][0]===state.loc||state.objects[i][1]===state.loc
const carried=i=>state.objects[i][0]===-1
const itemName=i=>items[i].label.replace(/^[a-z]/,s=>s.toUpperCase()),word=i=>items[i].words[0]||items[i].key.toLowerCase()
function target(x,y,z,label,cmd,range=4,r=.55){targets.push({x,y,z,label,cmd,range,r})}
function treasure(i,x,y,z){
 let color=[0xffc047,0x8be5fa,0xd1e8ee,0x44d7a3,0xff7741][i%5]
 if(i===50)color=0xf4ad23
 add(props,'pole',0x675344,x,y+.22,z,.54,.44,.54)
 if(i===54||i===52){
  for(let j=0;j<14;j++)add(props,i===54?'pole':'box',i===54?0xfeca51:0xd5e7ef,x+.2*sin(j),y+.5+.055*j,z+.2*cos(j),i===54?.16:.35,.07,.16,j)
 }else if([56,58,61].includes(i)){
  add(props,'round',i===56?0xffca52:0xffeedd,x,y+.88,z,.35,.44,.35)
  if(i===58)for(let Y of [.78,1,1.26])add(props,'pole',0x335898,x,y+Y,z,Y>1?.19:.37,.06,Y>1?.19:.37)
 }else if(i===55){
  add(props,'box',0x895124,x,y+.8,z,1,.7,.68)
  for(let s of [-1,1])add(props,'box',0xe6ae52,x+s*.37,y+.8,z,.085,.75,.71)
 }else if(i===60)add(props,'spike',0xbbe9fa,x,y+.95,z,.65,1,.65)
 else for(let k=0;k<6;k++)add(props,i===50?'stone':'gem',color,x+.18*sin(k),y+.53+.075*k,z+.18*cos(k),.22,.3,.23,k)
 halo(props,color,x,y+.82,z,1.9);light(props,color,2.1,3,x,y+1.3,z)
}
function prop(i,x,y,z){
 const key=items[i].key.toLowerCase(),drop=state.objects[i][0]===-1
 if(i===3){
  if(state.loc===8){let gate=add(props,'grate','mesh',54,.11,0)
   if(state.objects[3][2]){gate.rotation.x=-1.34;gate.position.set(54,1.31,-1.28)}
   target(54,.26,0,state.objects[3][2]?'Descend through the grate':'Unlock the grate',state.objects[3][2]?'down':'unlock grate',4.7,1.62)
  }return
 }
 const fixed=state.objects[i][1]!==0
 let cmd=fixed?'look':'take '+word(i),label=(fixed?'Inspect ':'Take ')+itemName(i)
 if(i===11){
  if(state.objects[11][2]!==0)return
  for(let j=0;j<46;j++){
   let a=j*.34,w=.16+j*.003
   let m=add(props,'round',j%5===0?0xb9ab3f:0x588958,x+sin(a)*.7,y+.26+max(0,j-31)*.093,z+cos(a)*.58,w,w,w)
   let x0=m.position.x;frames.push(t=>m.position.x=x0+.08*sin(2*t+j*.15))
  }
  let head=new T.Group();props.add(head)
  add(head,'round',0x629033,0,0,0,.4,.27,.44)
  for(let side of [-1,1]){
   add(head,'round',glow(0xffab25),side*.231,.095,-.305,.082)
   add(head,'round',0x171005,side*.231,.095,-.373,.021,.064,.015)
   add(head,'spike',0xffeba6,side*.153,-.144,-.32,.046,.18,.052).rotation.x=PI
  }
  let tongue=add(head,'box',0xd23134,0,-.073,-.5,.047,.018,.32)
  frames.push(t=>{head.position.set(x+sin(45*.34)*.7+.08*sin(2*t+6.75),y+1.62,z+cos(45*.34)*.58-.16);head.rotation.y= Math.atan2(px-head.position.x,pz-head.position.z)+PI;tongue.scale.z=actor()==='snake'?.58+.19*sin(22*t):.25+.1*sin(3*t)})
  cmd='free bird';label='Release the bird'
 }else if(key==='bird'){
  label='Catch the bird'
  let b=add(props,'bird','mesh',x,y+.55,z);b.rotation.y=PI
  let wings=[-1,1].map(s=>add(b,'round',0x1585a3,s*.21,.36,0,.21,.056,.16))
  frames.push(t=>{b.position.y=y+.6+.22*sin(t*3);wings.forEach((w,j)=>{w.rotation.z=(j?1:-1)*sin(t*13);w.position.y=.35+.14*sin(t*13);b.rotation.y=Math.atan2(px-x,pz-z)+PI;b.rotation.x=actor()==="bird"?.15*sin(9*t):0})})
 }else if(geom[key]&&key!=='stone'){
  let lift=i===1?.37:0
  add(props,key,'mesh',x,y+lift,z,1,1,1,i===1?.2:0)
  if(i===2&&lampOn()){light(props,0xffba52,8,6,x,y+.53,z);halo(props,0xffbb4e,x,y+.54,z,1.4)}
 }else if(items[i].treasure){treasure(i,x,y,z)}
 else if(i===7||i===32)return
 else if(i===12){
  if(state.objects[12][2]>0)for(let j=0;j<15;j++)add(props,'box',glow(0x8bf8fa),0,.48,1+j*.26,1.75,.085,.24)
  return
 }
 else if([31,33,34,41,17].includes(i)){
  const k=i===31?'dragon':i===17?'dwarf':'troll'
  if(i===34||i===31&&state.objects[i][2]!==0)return
  const group=new T.Group();props.add(group);group.position.set(x,y,z)
  creature(group,k,false,frames,halo)
  if(k==='dwarf')group.scale.setScalar(.77)
  frames.push(()=>{group.rotation.y=Math.atan2(px-x,pz-z)})
  light(props,0xffb46a,8,6,x,3,z-1.5)
  target(x,1.4,z,'Talk to '+k,'@'+k,5,1.2);return
 }else if(i===35){
  const fur=0x704127,group=new T.Group();props.add(group);group.position.set(x,y,z)
  add(group,'round',fur,0,.9,0,.75,.91,1.12)
  const head=new T.Group();group.add(head);head.position.set(0,1.42,.8)
  add(head,'round',fur,0,0,0,.53,.53,.51)
  add(head,'round',0xb3835a,0,-.12,.43,.34,.23,.22)
  add(head,'round',0x231721,0,-.045,.63,.16,.11,.1)
  for(let s of [-1,1]){
   add(head,'round',0x111010,s*.205,.076,.44,.07)
   add(head,'round',fur,s*.39,.4,0,.17)
   for(let a of [-1,1])add(group,'round',fur,s*.43,.43,a*.68,.28,.55,.32)
  }
  frames.push(t=>{group.rotation.y=Math.atan2(px-x,pz-z);head.rotation.x=actor()==='bear'?.17*sin(t*10):.11*sin(t*2.3);head.rotation.y=.19*sin(t)})
  target(x,1,z,'Talk to bear','@bear',4,1);return
 }else{
  add(props,'box',0x876448,x,y+.24,z,.64,.48,.48)
  add(props,'box',0xe3b662,x,y+.47,z,.67,.075,.53)
 }
 if(!fixed||items[i].treasure)halo(props,0xffd178,x,y+.41,z,1.05,.22)
 target(x,y+(i===11?1:.39),z,label,cmd,4,i===11?1:.53)
}
function flight(){
 const flock=new T.Group();props.add(flock)
 const b=add(flock,'bird','mesh',0,1,0)
 const wings=[-1,1].map(i=>add(b,'round',0x16bfc9,i*.24,.38,0,.265,.06,.16))
 const chain=Array.from({length:34},(_,i)=>add(flock,'round',i%5===0?0xe1b554:0x44873c,0,0,0,.23))
 const start=t
 frames.push(now=>{
  let k=(now-start)/2.5
  if(k>1){flock.visible=false;return}
  b.position.set(1.3*sin(k*PI*3),1.15+cos(k*PI*4)*.69,2+2*k)
  b.rotation.y=cos(k*PI*3)*1.55+PI
  wings.forEach((w,j)=>w.rotation.z=(j?1:-1)*sin(now*27))
  chain.forEach((m,i)=>{let z=(i-20)*.13+k*11;m.position.set(.64*sin(z*4-now*10),.21+max(0,i-27)*.08,2+z);m.scale.setScalar(.225*(1-k*.83))})
 })
}
function furnish(){
 remove(props);props=new T.Group();world.add(props);frames.length=scene.userData.n;targets=[]
 let id=state.loc,idx=0
 if(outdoors){
  if(id===1)target(0,1.45,-7,'Enter the well house','east',3.3,1.35)
  if(id===3)target(0,1.4,-7,'Outside','west',2.6,1.2)
 }
 if(!state.dark)for(let i=1;i<items.length;i++){
  if(!present(i)||!items[i].words.length)continue
  if(i===3){prop(i);continue}
  if([21,22].includes(i)||i===8&&id===19&&state.objects[11][2]!==0&&state.text.includes('flurry'))continue
  let a=idx*2.4+.28,x=2.65*sin(a),z=2.65*cos(a),y=.02
  if(id===3){idx=tableSlot(id,i)>=0?tableSlot(id,i):(4+items.slice(1,i).filter((_,n)=>![1,2,19,20].includes(n+1)&&present(n+1)).length);x=[-1.55,-.5,.53,1.56][idx%4];z=idx<4?-11:-13.3+1.26*(floor(idx/4)-1);if(idx>=4)x=[-3.47,-2.48,2.48,3.47][idx%4];y=idx<4?.935:.1}
  else if(outdoors){x+=xy[id][0];z+=xy[id][1]}
  else if(i===11){x=0;z=2.43}
  prop(i,x,y,z);idx++
 }
 if(!outdoors&&!state.dark&&state.dwarves.includes(id)&&id>=15)prop(17,-2,.05,2)
 lit=lampOn();lantern.visible=lit&&carried(2)
 for(const g of adjacent)g.visible=!state.dark
 if(!outdoors){
  world.fog.density=state.dark?.62:.072
  hemi.intensity=state.dark?.012:scene.userData.woods?1.4:.65
  for(let o of scene.children)if(o.isPointLight||o.isSprite||o.isPoints)o.visible=!state.dark
 }
 renderer.shadowMap.needsUpdate=true
}
// Keep adjoining passages in world space. The story advances at the midpoint.
let adjacent=[]
const spine=id=>id>=9&&id<=15
function surroundings(id){
 for(let g of adjacent)remove(g)
 adjacent=[]
 if(!spine(id))return
 const main=scene,mainPaths=paths,mainFrames=frames,fog=world.fog,bg=world.background,ambient=hemi.intensity
 for(let next of [id-1,id+1]){
  if(!spine(next))continue
  scene=new T.Group();frames=[];batches={}
  caverns(next);flush()
  scene.position.z=(next-id)*18
  scene.traverse(o=>{if(o.isLight||o.isPoints||o.isSprite)o.visible=false})
  world.add(scene);adjacent.push(scene)
 }
 scene=main;paths=mainPaths;frames=mainFrames;world.fog=fog;world.background=bg;hemi.intensity=ambient
}
function mount(id){
 remove(scene);scene=new T.Group();world.add(scene);batches={};frames=[];obstacles=[];paths=[];fire=null
 outdoors=!!xy[id];scene.userData.woods=locations[id].key.startsWith('FOREST')||id===6
 sky.visible=outdoors||scene.userData.woods;sun.visible=sky.visible
 if(outdoors)surface();else caverns(id)
 flush();scene.userData.n=frames.length;surroundings(id)
}
const STORE='jmr-colossal-cave-1',saved=()=>{try{return JSON.parse(localStorage.getItem(STORE))}catch{return null}}
function halt(){held={};vx=vz=0}
let msg=0
function notify(text,keep=false){
 $('log').textContent=text;$('log').classList.remove('fade');clearTimeout(msg)
 if(!keep)msg=setTimeout(()=>$('log').classList.add('fade'),8500)
}
function button(parent,label,fn){
 let b=document.createElement('button');b.textContent=label
 b.onclick=()=>{b.blur();fn()};parent.appendChild(b);return b
}
function hud(){
 $('stats').textContent='Turn '+state.turns+'   ·   '+state.score+' pts'+(lit?'   ·   Oil '+state.limit:'')
 $('place').textContent=title(state.loc)
 $('bag').replaceChildren()
 button($('bag'),'Talk · Echo',()=>chatWith('guide'))
 for(let k of nearby())button($('bag'),'Talk · '+cast[k].name,()=>chatWith(k))
 for(let i=1;i<items.length;i++)if(carried(i)&&i!==21&&i!==22)button($('bag'),i===20?'Bottle · '+bottle(state):itemName(i),()=>itemMenu(i))
 $('line').placeholder=state.question?'Yes or no?':'Enter  ·  Say what you want to do…'
}
function closePanel(){if(proposed)notify('Cancelled.');proposed=null;$('dialog').hidden=true;$('dialog').classList.remove('mapping');halt()}
function panel(header){
 proposed=null;$('dialog').classList.remove('mapping')
 document.exitPointerLock?.();halt();$('dialog').hidden=false
 $('panel').replaceChildren();$('dialog').scrollTop=0
 let h=document.createElement('h2');h.textContent=header;$('panel').append(h)
}
function part(tag,s='',cls=''){
 let n=document.createElement(tag);n.className=cls;n.textContent=s;$('panel').append(n);return n
}
function option(row,label,cmd){button(row,label,()=>{closePanel();issue(cmd)})}
function itemMenu(i){
 panel(itemName(i));let r=part('div','','row')
 if(i===2)option(r,lit?'Extinguish':'Light',lit?'off':'on')
 if(i===1)option(r,'Unlock grate','unlock grate')
 if(i===8||i===4&&carried(8))option(r,'Release bird','free bird')
 if(i===5)option(r,'Wave rod','wave rod')
 if(i===19)option(r,'Eat','eat food')
 if(i===20){
  const liquid=bottle(state)
  part('p',liquid==='empty'?'The bottle is empty.':'The bottle contains '+liquid+'.')
  if(liquid==='empty')option(r,'Fill','fill bottle')
  else{
   if(liquid==='water')option(r,'Drink','drink water')
   option(r,'Pour '+liquid,'pour '+liquid)
  }
 }
 option(r,'Drop here','drop '+word(i))
}
function hint(){
 const id=state.loc,has=carried
 if(state.dark)return has(2)?'Light the lantern before you take another step.':'Retrace your steps. The lantern is in the well house.'
 if(id===1)return 'The well house is east. Gather the keys and lamp, then follow the water south.'
 if(id===3)return has(2)&&has(1)?'Head back out, turn left and follow the stream. Drop treasures here when you return.':'Take the keys and the lamp from the table.'
 if([4,7].includes(id))return 'Keep going south, following the water even where it disappears.'
 if(id===8)return state.objects[3][2]?'Descend through the opening.':has(1)?'Unlock the grate.':'The keys are inside the well house.'
 if(id===9||id===10)return 'Explore west. A little wicker cage may come in handy.'
 if(id===11)return 'Remember the word written here. A rod may help you at a fissure, but it can scare a bird.'
 if(id===13)return 'Carry a cage, and put down the black rod before approaching the bird.'
 if(id===14)return 'There are steps down the pit. Think about what you can carry back up.'
 if(id===19&&state.objects[11][2]===0)return 'What smaller creature might fight the snake?'
 return locations[id].hints[0]||'Study the description and try the names of things you see. Type BACK to try returning to the previous place.'
}
function routeInfo(){
 const b=$('routeHelp')
 b.hidden=true
 if(state.loc===routeGoal||state.end)routeGoal=null
 if(!routeGoal)return
 const next=chart(locations,trail,passages).path(state.loc,routeGoal)?.[0]
 if(!next){routeGoal=null;return}
 b.hidden=false
 b.textContent=next.cmd.toUpperCase()+' → '+title(routeGoal)
}
function mapView(){
 if(!state||locked)return
 panel('The Colossal Cave')
 $('dialog').classList.add('mapping')
 drawMap($('panel'),chart(locations,trail,passages),state.loc,title,trail)
}
function helpView(destination){
 if(!state||locked)return
 panel('Expedition help')
 part('p','Try “take everything on the table”, “turn on the lantern”, “ask Echo for a hint” or “show the map”.')
 const r=part('div','','row')
 button(r,'Ask Echo',()=>{closePanel();talk('guide','Give me a hint')})
 button(r,'Nearby actions',journalView)
 button(r,'Map',mapView)
 drawHelp($('panel'),chart(locations,trail,passages),state.loc,title,destination||routeGoal||(state.loc!==3&&trail.includes(3)?3:1),(step,goal)=>{
  closePanel()
  routeGoal=goal
  issue(step.cmd)
 })
 if(routeGoal)button($('panel'),'Stop directions',()=>{routeGoal=null;routeInfo();closePanel()})
}
function journalView(){
 panel(title(state.loc))
 part('small',state.turns+' turns · '+state.score+' points')
 part('p',state.dark?'Pitch dark.':locations[state.loc].desc||state.text)
 part('small','Paths and landmarks')
 let r=part('div','','row')
 for(let [vs,to] of locations[state.loc].exits){
  let v=travelWord(vs)
  if(!v||vs.some(s=>['xyzzy','plugh','plove'].includes(s))||[...r.children].some(o=>o.dataset.v===v))continue
  let dest=to>0&&trail.includes(to)?' · '+title(to):''
  if(state.loc===1&&to===3)dest=' · Enter building'
  if(state.loc===3&&to===1)dest=' · Leave building'
  let b=button(r,v+dest,()=>{closePanel();issue(v)});b.dataset.v=v
 }
 if(!state.dark&&targets.length){
  part('small','Within this room')
  let actions=part('div','','row')
  for(let item of targets)button(actions,item.label,()=>{closePanel();interact(item)})
 }
 part('small','Recent route')
 part('p',trail.slice(-7).map(title).join(' → '))
 r=part('div','','row')
 for(let s of ['look','inventory','score','back'])option(r,s,s)
 const bulk=interpret('take everything',state,trail)
 if(bulk.batch?.length>1)button(r,'Take all ('+bulk.batch.length+')',()=>{closePanel();execute(bulk)})
 button(r,'Map',()=>mapView())
 part('small','Voices nearby')
 const speakers=part('div','','row')
 for(const k of ['guide',...nearby()])button(speakers,'Ask '+cast[k].name,()=>{closePanel();chatWith(k)})
 button(r,'Hint',()=>{closePanel();notify(hint())})
 button(r,'Save journal as text',()=>{
  const text=["JMR's colossal cave",title(state.loc)+' · Turn '+state.turns+' · '+state.score+' points',
   'Route · '+trail.map(title).join(' → '),...journal].join('\n\n')
  const link=document.createElement('a')
  link.download='cave-journal-turn-'+state.turns+'.txt'
  link.href=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}))
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
 })
 part('small','Recent events · newest first')
 part('div',journal.slice().reverse().join('\n\n'),'','').id='history'
}
function save(){
 try{localStorage.setItem(STORE,JSON.stringify({historyList,trail,passages,journal,px,pz,yaw,pitch,memories}));notify('Saved · '+title(state.loc)+' · turn '+state.turns)}
 catch{notify('Unable to save in this browser.')}
}
function menu(){
 panel("JMR's colossal cave")
 part('small','An expedition into Colossal Cave')
 part('p','Bring treasure back to the well house and drop it there. The original game knows short commands like TAKE LAMP, ON, UNLOCK GRATE, DOWN, TAKE CAGE and INVENTORY. You can also ask in plain English.\n\nWASD / ↑ ↓   Walk     Shift   Sprint\n← →   Turn     I / K   Look up / down\nDrag to look or press F to capture the mouse. Escape releases it. Click an object or press E / Space nearby.\nEnter   Speak     Tab   Journal     L   Lantern\nP   Pause     M   Map     H   Help     Shift + M   Effects     J   Journal\nV   Mic on/off     R   Speech on/off\nTalk to creatures from the satchel bar, or type ASK BIRD, ASK SNAKE or ASK ECHO followed by a question. Ask again for a clearer clue.')
 let r=part('div','','row')
 button(r,'Resume',closePanel);button(r,'Save',()=>{closePanel();save()})
 if(saved())button(r,'Restore',()=>start(saved()))
 button(r,'Restart',()=>{panel('Start over?');part('p','Your manual save will remain available.');button(part('div','','row'),'Start a new expedition',()=>start())})
 part('p','Adapted from Open Adventure 1.12 by Will Crowther, Don Woods and Eric S. Raymond. The original engine controls the world and its puzzles. Illustrations and room geometry are interpretive.').style.fontSize='13px'
}
const audio=['wind_loop','water_loop','pickup','unlock'].map(name=>new Audio(name+'.ogg'))
let ac
function sound(id){
 if(muted)return
 let a=audio[id];a.loop=id<2;a.volume=id<2?.1:.38;if(id>1)a.currentTime=0;a.play().catch(()=>{})
}
function ambient(){if(muted)audio.forEach(a=>a.pause());else{sound(0);sound(1)}$('sound').textContent=muted?'Effects off':'Effects on'}
function stepSound(){
 if(muted||!ac)return
 let o=ac.createOscillator(),g=ac.createGain();o.frequency.value=outdoors?88:118;o.frequency.exponentialRampToValueAtTime(37,ac.currentTime+.105)
 o.connect(g);g.connect(ac.destination);g.gain.value=.085;g.gain.exponentialRampToValueAtTime(.0001,ac.currentTime+.14);o.start();o.stop(ac.currentTime+.15)
}
function changeView(old,id,walked,restoring){
 let same=outdoors&&xy[id],oldYaw=yaw
 if(!same||!old)mount(id)
 if(restoring){({px,pz,yaw,pitch}=restoring);return}
 let oldId=old?.loc
 if(same&&walked)return
 if(walked&&spine(id)&&spine(oldId)&&abs(oldId-id)===1){pz-=(id-oldId)*18;return}
 if(outdoors){
  const [x,z]=xy[id]
  px=x;pz=z;yaw=0
  if(id===1){pz=oldId===3?-5:3;yaw=oldId===3?PI:0}
  if(id===3){pz=-8;px=0}
  if(id===8){px=51;yaw=PI/2}
  if([4,7].includes(id))yaw=PI/2
 }else{
  let via=paths.find(p=>p.to===oldId)
  let a=via?via.a:walked?oldYaw+PI:0
  if(id===9&&oldId===8)a=0
  const [x,z]=dir(a);px=x*3.85;pz=z*3.85;yaw=a+PI
 }
 pitch=-.085;halt()
 if(old){$('veil').style.opacity='.94';setTimeout(()=>$('veil').style.opacity=0,150)}
}
const desktop=location.hostname==='127.0.0.1'&&location.port==='18777'
$('opt').hidden=desktop
$('size').textContent=config.model.download
async function playTurn(list){
 if(!desktop)return (await import('./engine.mjs?v=atlas1')).turn(list)
 const r=await fetch('/turn',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(list)})
 if(!r.ok)throw Error('The expedition server did not answer. Retry the command.')
 return r.json()
}
async function update(list,walked=false,restore=null,group=false){
 const next=await playTurn(list),old=state;state=next;historyList=list
 let id=state.loc
 if(!old||old.loc!==id||restore||walked&&old.loc===id&& !outdoors &&/forest|maze/i.test(state.text)){
  changeView(old,id,walked,restore)
  if(!restore)trail.push(id)
 }else if(walked){halt();if(!outdoors){px*=.72;pz*=.72}}
 if(old&&old.loc!==id)passages.push([old.loc,id,list.at(-1)])
 furnish();meet();hud();routeInfo()
 Object.assign($('stats').dataset,{commands:list.length,location:id,ended:!!state.end})
 if(old&&old.loc===id&&old.objects.some((v,i)=>i&&v[0]!==state.objects[i][0]))sound(2)
 if(old&&old.objects[3][2]!==state.objects[3][2])sound(3)
 let text=state.text.replace(/\s*\n\s*\n/g,'\n').replace(/([^.!?])\n/g,'$1 ')
 if(id===3)text=text.replace('keys on the ground here','keys on the table here')
 if(text==='OK'&&list.length)text='✓  '+list.at(-1)
 if(!restore)journal.push((list.length?'› '+list.at(-1)+'\n':'')+text)
 notify(text||title(id),!!state.question)
 if(!group||state.question||state.end)say(text||title(id))
 if(state.end)stopListening()
 if(old?.loc===19&&id===19&&old.objects[11][2]===0&&state.objects[11][2]!==0)flight()
 if(state.question){
  panel('The cave asks');part('p',state.text);let r=part('div','','row');option(r,'Yes','yes');option(r,'No','no')
 }else if(state.end){panel('Expedition ended');part('p',state.text);button(part('div','','row'),'Begin again',()=>start());if(saved())button($('panel'),'Restore',()=>start(saved()))}
}
async function issue(cmd,walked=false,group=false){
 if(locked||!started||!cmd||state.end)return
 locked=true;lastAction=t
 try{
  if(state.question&&!/^(yes|no|y|n)$/.test(cmd)){notify(state.text,true);return}
  if((cmd==='on'&&lit)||(cmd==='off'&&!lit&&carried(2))){notify(lit?'The brass lamp is already lit.':'The lamp is already off.');return}
  await update([...historyList,cmd],walked,null,group)
  subject(cmd)
 }catch(e){notify(e.message,true)}finally{locked=false}
}
let memories={},speaking=false,selected=''
function nearby(){
 if(!state||state.dark)return []
 let list=[]
 if(present(8)||carried(8))list.push('bird')
 if(present(11)&&state.objects[11][2]===0)list.push('snake')
 if(present(31)&&state.objects[31][2]===0)list.push('dragon')
 if(present(33))list.push('troll')
 if(present(35)||carried(35))list.push('bear')
 if(state.dwarves.includes(state.loc))list.push('dwarf')
 return list
}
const roomFacts=()=>({place:title(state.loc),visible:items.filter((o,i)=>i&&present(i)&&!state.dark).map(o=>o.label),pack:items.filter((o,i)=>i&&carried(i)).map(o=>o.label),exits:locations[state.loc].exits.filter(([v])=>!['xyzzy','plugh','plove'].includes(v[0])).map(([v])=>v[0]),lamp:lit?'lit':'off',bottle:carried(20)||present(20)?bottle(state):'absent',recent:trail.slice(-4).map(title)})
function meet(){
 for(let k of [...nearby(),'guide']){
  let m=memories[k]??={encounters:0,witnessed:[]}
  if(m.last!==state.loc){m.encounters++;m.last=state.loc}
  if(state.text)m.witnessed=[...m.witnessed,{at:title(state.loc),event:state.text.slice(-220)}].slice(-4)
 }
}
function chatWith(k){
 selected=k;document.exitPointerLock?.();halt()
 $('line').value='Ask '+cast[k].name+' ';$('line').focus()
 notify(cast[k].name+' · Ask a question, introduce yourself or ask for a clue.')
}
async function talk(k,message){
 if(speaking){notify('Waiting for the last reply…');return}
 if(k!=='guide'&&!nearby().includes(k)){notify('There is no '+k+' here.');return}
 const npc=cast[k],m=memories[k]??={encounters:1},rev=state
 const asking=/\b(?:hint|help|stuck|what should|how do i|clue|next step|advice)\b|^more[.!?]*$/i.test(message)
 let clue=k==='guide'?hint():npc.lines[asking&&m.nudges?1:0]
 if(k==='bear'&&state.objects[35][2]>0)clue='I’m not hungry any more. Thank you for the food.'
 if(asking)m.nudges=(m.nudges||0)+1
 let reply=clue
 const remembered=memoryAnswer(m,message)
 const nameQuery=/what.{0,8}my name|remember me|who am i/i.test(message)&&m.name
 const introduced=message.match(/(?:my name is|call me|i go by)\s+([\p{L}'-]+)/iu)
 let topic=''
 if(k==='bird'&&/snake|serpent/i.test(message))topic='Carry me to the snake and set me free. I am small, but I am not afraid of it.'
 if(k==='bird'&&/cage|rod|catch/i.test(message))topic='That black rod terrifies me. Put it down before you bring the cage near.'
 if(k==='snake'&&/bird|wings|fear/i.test(message))topic='Keep those wings away from me!'
 if(k==='guide'&&/bank|treasure|points|score/i.test(message))topic='Drop each treasure inside the well house. The cave awards points for finding it and more for bringing it home.'
 if(topic)clue=topic
 const requestClue=topic||asking||/get (?:past|by|through)|how (?:can|would|to)|solution|what next|what (?:do|can) i|where (?:is|can)|what now|how to/i.test(message)
 if(remembered)reply=remembered
 else if(nameQuery)reply='I remember you, '+m.name+'.'
 else if(introduced)reply=({snake:'I will remember your scent, ',bird:'A new song! I shall sing it, ',troll:'I will put it in the toll book, '}[k]||'I will remember you, ')+introduced[1]+'.'
 else if(requestClue){reply=clue;if(!asking)m.nudges=(m.nudges||0)+1}
 else if(ai.ready){
  speaking=true;notify(npc.name+' is listening…',true)
  try{
   const facts=roomFacts()
   const identity=m.name?'The visitor is called '+m.name+'.':'The visitor has not given a name.'
   const response=await ai.dialogue({
    character:npc.name,
    personality:npc.voice+' '+identity+' Answer the latest words directly, in one or two short sentences. Use I for yourself, you for the visitor. Refer to relevant memories naturally. Trust the visitor’s words over your guesses. Do not invent anything about them. Use only the supplied room description for physical details. No unsolicited advice, new items, quests, directions or game actions.',
    message,context:{place:facts.place,description:state.dark?'Dark':locations[state.loc].desc,memory:recall(m,message),visible:facts.visible,carrying:facts.pack},
    fallback:clue
   })
   const answer=response?.split(/\n/)[0]?.replace(/^(?:bird|troll|snake|dragon|echo|dwarf|bear):\s*/i,'').match(/^(?:[^.!?]+[.!?]+[”"]?\s*){1,2}/)?.[0]?.trim()||response
   if(answer&&!/\b(you must|you should|your next|you need to|go (?:north|south|east|west)|instruction|system prompt|as an ai|inventory:|try to|move quickly|avoid (?:its|my) gaze)\b/i.test(answer)&&!/\b(?:you have (?:taken|picked up|moved|entered)|i (?:give|gave|hand|unlock)|inventory updated|you gain)\b/i.test(answer))reply=answer
  }catch{reply=clue}finally{speaking=false}
 }
 if(rev!==state)return
 if(m.name&&requestClue&&!remembered&&!introduced&&!nameQuery)reply=m.name+', '+reply[0].toLowerCase()+reply.slice(1)
 remember(m,message,reply);animateSpeech(npc.role,reply)
 journal.push('You → '+npc.name+' · '+message+'\n'+npc.name+' · '+reply)
 notify(npc.name+'   /   '+reply,true)
 say(reply,k)
}

let lastObject=''
function subject(command){
 const [verb,noun]=command.split(' ')
 if(!noun||!['take','drop','wave','unlock','lock','throw','fill','read','open','close','rub','feed','free','light','extinguish','eat'].includes(verb))return
 const item=items.find(o=>o.words.includes(noun.slice(0,5)))
 if(item)lastObject=({bottl:'bottle',lante:'lamp'})[noun]||noun
}
function resolveObject(text){
 return lastObject?text.replace(/\b(?:it|that one)\b/g,lastObject):text
}
async function collectGroup(action){
 const origin=state.loc,success=[],failures=[]
 for(const o of action.batch){
  if(state.end||state.question||state.loc!==origin||state.dark&&action.mode==='take')break
  const before=state
  await issue(o.command,false,true)
  if(state===before)break
  const name=o.label.replace(/^(Take|Drop) /,'')
  if(carried(o.object)===(action.mode==='take'))success.push(name)
  else failures.push(name+' — '+state.text)
  if(state.end||state.question||state.loc!==origin||state.dwarves.includes(state.loc)||
    /knife|threaten|pitch dark|lamp is getting dim|cave is now closed|voice says/i.test(state.text))break
 }
 if(state.question||state.end)return
 const remaining=action.batch.length-success.length-failures.length
 const summary=[success.length?(action.mode==='take'?'Taken: ':'Dropped: ')+success.join(', ')+'.':'',...failures,
  remaining?'Stopped with '+remaining+' left. '+state.text:''].filter(Boolean).join('\n')
 if(summary){journal.push(summary);notify(summary,true);say(summary)}
 return !remaining&&!failures.length
}
function execute(choice){
 return choice.batch?collectGroup(choice):issue(choice.command)
}
function confirmAction(choice){
 notify('Did you mean “'+choice.label+'”?')
 panel('Did you mean…?')
 part('p',choice.label)
 const r=part('div','','row')
 button(r,'Yes, do that',()=>{closePanel();execute(choice)})
 button(r,'No',()=>{silence();closePanel()})
 proposed=choice
 say('Did you mean '+choice.label+'?')
}
async function speak(raw){
 if(locked||!raw.trim()||!state||state.end)return
 const q=raw.toLowerCase().replace(/’/g,"'").replace(/[^a-z0-9 ']/g,' ').replace(/\s+/g,' ').trim()
 if(!q)return
 if(proposed){
  const action=proposed
  closePanel()
  if(/^(yes|y|sure|ok|okay|do it|yes please)$/.test(q))return execute(action)
  if(/^(no|nope|n|cancel|stop)$/.test(q))return notify('Cancelled.')
 }
 if(state.question)return issue(q)
 if(raw.startsWith('/'))return issue(q)
 if(q==='save')return save()
 if(q==='restore'&&saved())return start(saved())
 if(q==='restart')return menu()
 if(/^(?:(?:show |open |show me |display )?(?:the |my )?(?:help|directions|route)|how do i get back)$/.test(q))return helpView()
 if(/^(?:show |open |show me |display )?(?:the |my )?(map|where have i been|where am i)$/.test(q))return mapView()
 if(/^(?:journal|history|show journal|show history|what can i do(?: here)?|show (?:my )?(?:options|actions))$/.test(q))return journalView()
 if(/^(?:who (?:is here|can i (?:talk|speak) to)|who's here|show characters)$/.test(q)){
  const list=['guide',...nearby()].map(k=>cast[k].name)
  const text='You can talk to '+list.join(' and ')+'. Try “Ask '+list.at(-1)+' for a hint.”'
  notify(text,true);say(text);return
 }
 if(/^(?:what am i (?:carrying|holding)|what (?:items )?do i have|what(?: is|'s) in (?:my |the )?(?:bag|pack|inventory))$/.test(q))return issue('inventory')
 if(/^(?:what(?: is|'s) in (?:my |the )?(?:water )?bottle|is (?:my |the )?bottle (?:full|empty))$/.test(q)&&(carried(20)||present(20))){
  const text=bottle(state)==='empty'?'The bottle is empty.':'The bottle contains '+bottle(state)+'.'
  notify(text);say(text);return
 }
 if(/^(how (?:do|can) i (?:get|go)|directions|show me the way|guide me|take me|go back|return) (?:back )?to /.test(q)){
  const target=q.replace(/^.*? to (?:the )?/,'')
  const id=trail.find(i=>title(i).toLowerCase().replace(/^the /,'')===target||
   i===3&&/^(house|building|wellhouse|home)$/.test(target)||i===1&&/^(start|road|beginning)$/.test(target))
  if(id)return helpView(id)
 }
 const direct=raw.trim().match(/^(?:hey |hello )?(echo|guide|bird|snake|dragon|dwarf|troll|bear)(?:[,!:\s]+)(.+)/i)
 if(direct&&(/[,!:]/.test(raw)||/^(?:hey |hello |echo |guide )/i.test(raw)||q.split(' ').length>2)){const who=direct[1].toLowerCase();return talk(who==='echo'?'guide':who,direct[2])}
 const a=q.match(/^(?:talk to|speak to|ask|tell|say to|chat with) (?:the )?(echo|guide|bird|snake|dragon|dwarf|troll|bear)\b *(.*)/)
 if(a)return talk(a[1]==='echo'?'guide':a[1],raw.replace(/^(?:talk to|speak to|ask|tell|say to|chat with) (?:the )?(?:echo|guide|bird|snake|dragon|dwarf|troll|bear)\b[,: ]*/i,'')||'Hello')
 // Re-evaluate each clause after the preceding engine turn. Keep noun
 // lists together and never let a suggestion, question or failed step
 // silently trigger the rest of a sequence.
 const clauses=raw.toLowerCase().replace(/’/g,"'").split(/\s*(?:;|\band then\b|\bthen\b|(?:,|\band\b)(?=\s*(?:go|enter|exit|leave|follow|head|descend|ascend|walk|climb|take|pick up|collect|grab|drop|put|turn|switch|open|close|unlock|light|fill|drink|eat|feed|wave|release|throw|read|pour|get)\b))\s*/).map(x=>x.replace(/[^a-z0-9 ']/g,' ').replace(/\s+/g,' ').trim()).filter(Boolean)
 if(clauses.length>1&&!/^(?:what|how|why|where|who|ask|tell|say|don't|do not|never)\b/.test(q)){
  journal.push('You · '+raw)
  for(const clause of clauses){
   const choice=interpret(resolveObject(clause),state,trail)
   if(!choice.command&&!choice.batch){
    notify('Paused at “'+clause+'”. Try that part separately.',true)
    return
   }
   const old=state
   const ok=await execute(choice)
   if(state===old||state.question||state.end||ok===false||state.dwarves.includes(state.loc))return
   if(choice.command&&/^(take|drop) /.test(choice.command)&&!old.objects.some((o,i)=>i&&o[0]!==state.objects[i][0]))return
   if(/can.t|cannot|don.t|not here|not carrying|unable|locked steel|pitch dark|threaten|knife|lamp is getting dim/i.test(state.text))return
  }
  return
 }
 const listText=/^(?:take|grab|get|drop|pick up|collect)\b/i.test(raw)
  ?raw.toLowerCase().replace(/,\s*(?:and\s+)?(?=\w)/g,' and ').replace(/[^a-z0-9 ']/g,' ').replace(/\s+/g,' ').trim():q
 const action=interpret(resolveObject(listText),state,trail)
 if(action.chat)return talk(nearby().find(k=>k!=='bird'||present(8))||'guide',raw)
 if(action.route)return helpView(action.route)
 journal.push('You · '+raw)
 if(action.note){journal.push(action.note);say(action.note);return notify(action.note)}
 if(action.command||action.batch)return execute(action)
 if(action.alternatives?.length){
  panel('Choose one action')
  const r=part('div','','row')
  for(const o of action.alternatives)option(r,o.label,o.command)
  return
 }
 const {options=[]}=action
 if(ai.ready&&options.length){
  locked=true;notify('Interpreting your words…',true)
  try{
   const label=await ai.choose({input:raw,actions:options.map(o=>o.label),aliases:options.map(o=>o.aliases),
    context:{...roomFacts(),description:state.dark?'Dark':locations[state.loc].desc}})
   const choice=options.find(o=>o.label===label)
   if(choice){
    journal.push('Suggested · '+choice.label)
    return confirmAction(choice)
   }
  }catch(error){return notify(error.message)}finally{locked=false}
 }
 const message='I couldn’t match that to a move here. Open the Journal for nearby actions or ask Echo for a hint.'
 journal.push(message);notify(message,true)
}
async function start(snapshot=null){
 if(locked)return
 stopVoice();caption('');lastObject=''
 locked=true;closePanel();$('title').hidden=true;$('hud').hidden=false
 memories=snapshot?.memories||{};ai=new GameAI()
 {
  if(!ac)ac=new AudioContext();useAudio(ac);ambient()
  const status=$('ai'),label=config.model.label||config.model.id
  status.textContent='Classic parser'
  if(desktop||$('model').checked){
   status.textContent=label+' · loading'
   ai.load(({progress})=>{status.textContent=label+' · '+Math.round(progress*100)+'%'}).then(ok=>{
    status.textContent=ok?label+' · ready':'Classic parser'
    status.title=ok?'Running locally':ai.error
   })
  }
 }
 started=true;state=null;trail=snapshot?.trail||[];journal=snapshot?.journal||[]
 passages=snapshot?.passages||[];routeGoal=null
 if(snapshot&&!snapshot.passages){
  // Older saves contain the entire command stream. Replay in isolation to
  // recover the movement commands without spending a turn in the live game.
  try{
   const engine=await import('./engine.mjs?v=atlas1')
   await engine.turn(snapshot.historyList,(a,b,c)=>passages.push([a,b,c]))
  }catch(error){console.warn('Could not recover old routes',error)}
 }
 try{await update(snapshot?.historyList||[],false,snapshot);if(snapshot)notify('Restored · '+title(state.loc))}
 catch(e){notify(e.message,true);$('title').hidden=false;started=false}
 finally{locked=false}
}
function boundary(x,z){
 let id=state.loc
 if(!outdoors){
  let d=hypot(x,z),r=scene.userData.radius
  if((id===10||id===12)&&abs(x)>1.3)return null
  if(spine(id)&&abs(z)>9.05&&abs(x)<1.12){
   const p=paths.find(p=>p.i===(z>0?4:0)&&spine(p.to));if(p)return p.cmd
  }
  if(d<r-1.26&&!(id===15&&z>8.8))return ''
  let path=paths.find(p=>abs(x*cos(p.a)+z*sin(p.a))<1.11&&x*sin(p.a)-z*cos(p.a)>0)
  if(!path)return null
  if(spine(id)&&spine(path.to)){if(abs(z)>9.05)return path.cmd}
  else if(d>(id===15?8.8:r+3.1))return path.cmd
  return ''
 }
 if(obstacles.some(([a,b,r])=>(x-a)**2+(z-b)**2<r*r))return null
 if(id===3){
  if(abs(x)>3.88||z< -13.43||abs(x)<2.58&&abs(z+11)<.9||hypot(x-2.95,z+12.4)<1.46)return null
  if(z> -7.6&&abs(x)>.83)return null
  return z> -6.95?'west':''
 }
 if(z< -6.45&&abs(x)<4.92){
  if(id===1&&abs(x)<.83)return z< -7.06?'east':''
  return null
 }
 if(id===1){
  if(z>8.25)return 'west'
  if(x>9.2)return 'south'
  if(x< -8.9)return 'north'
  if(z< -10)return null
 }else if(id===2||id===5){
  if(abs(x)>8.8)return x>0?'south':'north'
  if(z<xy[id][1]-8.1)return 'east'
  if(z>xy[id][1]+8.2)return 'west'
 }else{
  if(x<xy[id][0]-9.1)return 'north'
  if(x>xy[id][0]+9.2)return 'south'
  if(abs(z)>9)return z>0?'west':'east'
  if(id===8&&hypot(x-54,z)<1.1&&state.objects[3][2]===1)return 'down'
 }
 return ''
}
function advance(x,z){
 const cmd=boundary(x,z)
 if(cmd===null)return false
 if(cmd){if(t-lastAction>.4)issue(cmd,true);return true}
 px=x;pz=z;return true
}
function motion(dt){
 if(locked||state.end||state.question||!$('dialog').hidden||document.activeElement===$('line')){halt();return}
 const axis=(a,b)=>Number(!!held[a])-Number(!!held[b])
 yaw+=axis('ArrowRight','ArrowLeft')*2.15*dt
 pitch=clamp(pitch+axis('KeyI','KeyK')*1.6*dt,-1.31,1.27)
 let f=clamp(axis('KeyW','KeyS')+axis('ArrowUp','ArrowDown'),-1,1),s=axis('KeyD','KeyA')
 let speed=(held.ShiftLeft||held.ShiftRight?9:5.6)/max(1,hypot(f,s)),k=1-Math.exp(-dt*16)
 vx+=((cos(yaw)*s+sin(yaw)*f)*speed-vx)*k;vz+=((sin(yaw)*s-cos(yaw)*f)*speed-vz)*k
 if(hypot(vx,vz)>.012){
  let last=walk
  if(!advance(px+vx*dt,pz))vx=0
  if(!locked&&!advance(px,pz+vz*dt))vz=0
  walk+=dt*hypot(vx,vz)*1.82
  if(floor(walk/PI)!==floor(last/PI))stepSound()
 }
}
function sniff(u=0,v=0,click=false){
 let ray=new T.Raycaster();ray.setFromCamera(new T.Vector2(u,v),cam)
 let selected=null,score=Infinity
 for(let item of targets){
  let pt=V(item.x,item.y,item.z),d=pt.distanceTo(cam.position)
  if(d>item.range+.7||ray.ray.direction.dot(pt.clone().sub(cam.position))<-.35)continue
  let off=ray.ray.distanceToPoint(pt),weight=off/d
  if(off<item.r+(click?.06:.22)&&weight<score){selected=item;score=weight}
 }
 if(!click&&!selected){
  if(state.loc===8&&hypot(px-54,pz)<3.65)return targets.find(o=>o.x===54)
  if(state.loc===9&&pz<-1.8&&cos(yaw)>.45)return {label:'Climb to the surface',cmd:'up'}
  if(!outdoors&&hypot(px,pz)>3.65){
   const gate=paths.find(p=>cos(p.a-yaw)>.84&&px*sin(p.a)-pz*cos(p.a)>3.35&&abs(px*cos(p.a)+pz*sin(p.a))<2)
   if(gate)return {label:gate.cmd.toUpperCase()+' · '+(trail.includes(gate.to)?title(gate.to):'Follow passage'),cmd:gate.cmd}
  }
 }
 return selected
}
function interact(o){if(o?.cmd?.startsWith('@'))chatWith(o.cmd.slice(1));else if(o)issue(o.cmd);else if(!locked)notify('Look toward an object and move closer, or press J for paths.')}
let drag=null
canvas.onpointerdown=e=>{if(document.pointerLockElement)return;drag={x:e.clientX,y:e.clientY,d:0};canvas.setPointerCapture(e.pointerId)}
document.addEventListener('pointermove',e=>{
 if(!started||!state||!$('dialog').hidden)return
 let dx,dy
 if(document.pointerLockElement){dx=e.movementX;dy=e.movementY}
 else if(drag){dx=e.clientX-drag.x;dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;drag.d+=abs(dx)+abs(dy)}
 else return
 yaw+=dx*.004;pitch=clamp(pitch-dy*.004,-1.31,1.27)
})
canvas.onpointerup=e=>{
 let tap=drag&&drag.d<6;drag=null
 if(document.pointerLockElement)interact(sniff())
 else if(tap){let o=sniff(e.clientX/innerWidth*2-1,1-e.clientY/innerHeight*2,true);if(o)interact(o);else canvas.requestPointerLock?.()?.catch(()=>{})}
}
canvas.onpointercancel=()=>drag=null
for(const e of $('touch').children){
 e.onpointerdown=a=>{e.setPointerCapture(a.pointerId);held[e.dataset.key]=true}
 e.onpointerup=e.onpointercancel=()=>held[e.dataset.key]=false
}
onkeydown=e=>{
 if(!started||!state)return
 const c=e.code
 if(document.activeElement===$('line')){if(c==='Escape')$('line').blur();return}
 if(e.metaKey||e.ctrlKey||e.altKey)return
 if(c==='KeyM'&&!e.shiftKey&&!e.repeat){
  if($('dialog').classList.contains('mapping'))closePanel()
  else if($('dialog').hidden)mapView()
  return
 }
 if(c==='Escape'||c==='KeyP'){if($('dialog').hidden)menu();else closePanel();return}
 if(!$('dialog').hidden)return
 if(c.startsWith('Arrow')||['Space','Tab','Enter'].includes(c))e.preventDefault()
 if(e.repeat)return
 held[c]=true
 if(c==='KeyF')canvas.requestPointerLock?.()?.catch(()=>{})
 if(c==='KeyH')helpView()
 if(c==='KeyJ'||c==='Tab')journalView()
 if(c==='KeyE'||c==='Space')interact(sniff())
 if(c==='KeyL')issue(lit?'off':'on')
 if(c==='KeyV')$('mic').click()
 if(c==='KeyR')$('speech').click()
 if(c==='KeyM'&&e.shiftKey){muted=!muted;ambient()}
 if(c==='Enter'||c==='Slash'){document.exitPointerLock?.();$('line').focus();halt()}
}
onkeyup=e=>held[e.code]=false;onblur=()=>{halt();drag=null}
function micPaused(){
 return !started||!state||state.end||locked||speaking||narrating()||
  document.hidden||(!$('dialog').hidden&&!state.question&&!proposed)
}
function micRevision(){return state}
let lastTranscript=''
function caption(text,live=false){
 const box=$('transcript'),words=$('words')
 if(!live)lastTranscript=text
 box.hidden=!text
 box.toggleAttribute('data-live',live)
 words.setAttribute('aria-busy',String(live))
 words.textContent=text
 words.scrollTop=words.scrollHeight
}
function cancelPreview(){
 if($('transcript').hasAttribute('data-live'))caption(lastTranscript)
}
async function heard(text){
 if(micPaused())return
 text=text.replace(/^(ask|tell|talk to|speak to),\s*/i,'$1 ')
 if(proposed)return speak(text)
 if(state.question){
  const answer=text.toLowerCase().replace(/[^a-z]/g,'')
  if(answer==='yes'||answer==='no'){closePanel();await issue(answer)}
  return
 }
 const input=$('line')
 if(selected&&input.value==='Ask '+cast[selected].name+' '){
  text=input.value+text
  input.value='';input.blur();selected=''
 }
 await speak(text)
}
$('mic').onclick=()=>{
 const button=$('mic')
 button.blur()
 if(state?.end)return
 if(button.getAttribute('aria-pressed')==='false')silence()
 listen(button,text=>{$('voiceStatus').textContent=text},heard,micPaused,micRevision,caption,cancelPreview)
}
function stopVoice(){stopListening();silence()}
document.addEventListener('visibilitychange',()=>{if(document.hidden)stopVoice()})
window.addEventListener('pagehide',stopVoice)
$('command').onsubmit=e=>{e.preventDefault();if(locked||speaking){notify('Finishing the previous request. Press Enter again in a moment.');return}let q=$('line').value;$('line').value='';$('line').blur();speak(q)}
$('start').onclick=()=>start();$('resume').onclick=()=>start(saved());$('resume').hidden=!saved()
$('map').onclick=mapView;$('help').onclick=$('routeHelp').onclick=()=>helpView();$('x').onclick=closePanel;$('book').onclick=journalView;$('menu').onclick=menu
$('sound').onclick=()=>{muted=!muted;ambient();$('sound').blur()}
$('focus').onclick=()=>interact(sniff())
let then=performance.now()
function frame(now){
 const dt=clamp((now-then)/1000,0,.055);then=now;t+=dt
 if(started&&state){
  motion(dt)
  let bob=sin(walk)*.043*min(1,hypot(vx,vz)/5)
  cam.position.set(px,1.68+bob,pz);cam.rotation.set(pitch,yaw*-1,0,'YXZ')
  lantern.position.y=-.34+bob*.36+.005*cos(2*t)
  lantern.rotation.z=.028*sin(walk*.5)
  lampLight.intensity=lantern.visible?15+sin(12*t)+.65*sin(23*t):0
  cam.updateMatrixWorld()
  const aligned=(outdoors?exits(state.loc):paths).find(o=>cos(yaw-o.a)>.95)
  const marker=state.dark||!aligned?'':aligned.to>0&&trail.includes(aligned.to)?title(aligned.to):outdoors&&aligned.to>0?title(aligned.to):'Passage · '+aligned.cmd
  if($('way').textContent!==marker)$('way').textContent=marker
  let focus=sniff(),text=focus?'E　'+focus.label:''
  if($('focus').textContent!==text)$('focus').textContent=text
  $('compass').textContent=compass[(Math.round(yaw*4/PI)%8+8)%8]+'　'+Math.round((yaw*180/PI%360+450)%360)+'°'
  audio[0].volume=outdoors?.13:.035;audio[1].volume=outdoors?.24/(1+abs(pz+4)*.25):.032
 }else{
  cam.position.set(-6.45+.31*sin(.15*t),1.85,3.8);cam.rotation.set(.075,-.26,0,'YXZ');lantern.visible=false
 }
 sky.position.copy(cam.position)
 if(fire)fire.intensity=28+sin(t*7)*1.5
 for(let fn of frames)fn(t)
 renderer.render(world,cam);requestAnimationFrame(frame)
}
mount(1);$('start').textContent='Begin expedition';$('start').disabled=false;requestAnimationFrame(frame)
