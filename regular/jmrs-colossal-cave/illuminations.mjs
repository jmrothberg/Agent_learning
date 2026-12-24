// Hand-drawn stamps for the expedition parchment. Coordinates are local to
// each landmark so the art can be inked at any zoom and in discovery order.
const use=(id,x=0,y=0,s=1,r=0)=>`<use href="#${id}" transform="translate(${x} ${y}) rotate(${r}) scale(${s})"/>`
const ridge='<path fill="#ceb078" d="M-63 5L-30-28-21-17-6-49 13-18 24-35 60 6Q26 0 11 6T-63 5Z"/><path fill="#886243" d="M-6-49L-8-28-2-31-12-10-8-13-19 3-6-3 7 1 13-18ZM24-35L21-18 15-3 29 1 40-2Z"/><path fill="#ffedbb" d="M-6-49L-18-24-10-30-8-24-4-34 5-31ZM24-35L17-22 24-25 29-20Z"/><path d="M-52 1l21-23-8 13 9-6-8 12m9 0 7-8m25 3 4-5M34-9l10 9m-4-7 8 8M-47 6h21m19 0 19 1" fill="none"/>'
const pine='<path fill="#465c43" d="M-1 1V-7H-12L-5-16-10-15-4-24-7-23 0-39 6-24 3-25 10-16 5-17 12-8 2-7 2 1Z"/><path stroke="#b7b56e" fill="none" d="M-8-10L0-13-3-12M-6-18L0-21M-3-26L0-29"/>'
const house='<path fill="#e8cc93" d="M-29 0V-27L-10-44 29-29V-4L-9 3Z"/><path fill="#a07451" d="M-8-21L29-28V-4L-8 3Z"/><path fill="#963e2b" d="M-35-20L-13-48 20-50 36-24-5-19-13-38-28-20Z"/><path fill="#dcc08e" d="M9-41V-55L16-56V-42Z"/><path fill="#452d1f" d="M-22 0V-14Q-17-18-14-13V1Z"/><path fill="#ffdf72" d="M0-13L7-14V-6L0-5ZM15-16L22-17V-9L15-8Z"/><path fill="none" d="M-3-40L24-42M1-34L28-36M4-28L32-30M-23-20H-17M-28-8H-25M13-59C9-64 27-62 22-68"/>' 
const cave='<path fill="#aa845b" d="M-38 4L-29-17-20-24-15-32 6-36 19-28 29-24 36 3Z"/><path fill="#322820" d="M-20 4Q-18-24-1-24T21 4Z"/><path fill="#d1b580" d="M-12-21L-8-11-5-24 1-16 7-23 11-14 14-21 0-27Z"/><path fill="none" d="M-34-1L-23-12-28-4M-21-19L-13-26-12-30M15-25L23-17M26-11L29 0M-16 6H21"/>'
const crystal='<path fill="#388580" d="M-6 0L-13-28-4-43 6-31 8 0ZM8-1L10-22 24-33 24-20 13 1ZM-20 2L-30-18-29-27-17-22-10 1Z"/><path fill="#a9cfb5" d="M-4-43L-4-25-13-28ZM-4-25L6-31 1-1ZM10-22L24-33 15-17ZM-29-27L-24-15-17-22Z"/>'
const sign='<path fill="#99643a" d="M-4 4L-2-43 2-47 5 4Z"/><path fill="#ebc486" d="M-23-40L17-38 27-30 18-25-24-28ZM-29-17L-21-24 19-22 20-10-22-12Z"/><path d="M-16-34L11-32M-10-30L1-29M-18-18H10M-8-15L5-14" fill="none"/>'
const bars='<path fill="#49342b" d="M-34 1L-17-16 26-15 38 0 3 10Z"/><path fill="none" stroke="#b99a67" stroke-width="3" d="M-22-2L-7-15M-10 3L3-15M1 5L13-15M13 3L22-13M24 1L28-9M-23-9L31-5M-27-3L24 1"/>'
const bird='<path fill="#b43f28" d="M-34-20Q-24-8-5-23Q6-44 15-28L24-25 14-22Q11-2-12-9L-25-3-21-10Z"/><circle cx="9" cy="-29" r="2" fill="#fff3c7"/><path fill="#dea64c" d="M-1-15Q-15-34-28-32L-17-20-24-22Q-14-10-1-15Z"/><path fill="none" d="M-7-8L-4-2M-1-8L2-3M-24 1Q-9-3 17-4L30-10M16-4L26-1"/>'
const pillar='<path fill="#d0ac76" d="M-8 0V-5H-5V-38H-9V-42H9V-38H5V-5H8V0ZM-2-36V-8M2-38V-5"/>'
const chest='<path fill="#a75f31" d="M-24 0V-23Q-22-34-10-34H13Q24-34 24-23V0Z"/><path fill="#efd16d" d="M-19-32H-14V0H-19ZM14-32H19V0H14ZM-24-20H24V-16H-24ZM-5-20H5V-11H-5Z"/><path stroke="#e7a43e" d="M-28-39V-23M-36-31H-20M13-49V-37M7-43H19"/>'
const spire='<path fill="#806449" d="M-35 1L-20-22-18-6-9-40 1-17 9-35 16-14 24-19 30 3Z"/><path fill="#4b372e" d="M-30 3L-14-9-9 0 4-19 17-4 38 2Z"/>'
const lantern='<path fill="#ffda66" d="M-8-24H8L10-7H-10Z"/><path fill="#873722" d="M-9-24L-5-30H5L9-24ZM-10-7H10L13-2H-13Z"/><path d="M-5-30Q0-46 5-30M0-22V-7M-19-18H-12M11-18H20M13-26L18-31M-13-26L-17-32" fill="none"/>'
const whirl='<ellipse cy="-7" rx="38" ry="12" fill="#422f29"/><path stroke="#b78d57" fill="none" d="M-30-5C-30-17 28-19 30-8S-26 3-24-7 22-14 20-7-14-2-14-7 7-10 8-6"/>'
const stream='<path fill="#72a09a" d="M-12-32Q30-22-3-16T7-2L36 5Q-14 8-20-4T-7-20-12-32Z"/><path stroke="#fff3c7" fill="none" d="M-12-9Q-14-3-2-2M1-21L-6-19M3 2L17 3"/>'
export function definitions(){
 const symbols={ridge,pine,house,cave,crystal,sign,bars,bird,pillar,chest,spire,lantern,whirl,stream}
 return '<defs>'+Object.entries(symbols).map(([id,art])=>`<g id="${id}" stroke="#493324" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round">${art}</g>`).join('')+'</defs>'
}
export function landmark(id,key){
 const grove=use('pine',-34,0,.85)+use('pine',-24,0,1.25)+use('pine',28,1,.94)+use('pine',40,-1,.6)
 if(id===1)return grove+use('sign')
 if(id===3)return grove+use('house')
 if(id===8)return use('ridge',0,-6,.64)+use('bars')
 if(id===9)return use('cave')+use('bars',0,-28,.62)
 if(id===13)return use('spire',-2,1,.81)+use('bird',8,-31,1.13)
 if(id===7)return use('spire',-21,0,.77)+use('whirl',8,3,.65)+use('stream',4,-5,.9)
 if(id===4||/BANK|SHORE|RESER|RIVER|STREAM/.test(key))return use('ridge',0,-12,.79)+grove+use('stream',0,3,.92)
 if(id===2||id===5||/HILL|CLIFF|FOREST/.test(key))return use('ridge')+grove+use('pine',3,5)
 if(id===18||/NUGGET|GOLD|TREASURE/.test(key))return use('chest')
 if(/HALL|KING|GIANT/.test(key))return use('pillar',-20)+use('pillar',20)+use('pillar',0,-6,1.18)+'<path fill="#ac8558" stroke="#483526" stroke-width="2" d="M-33-44L0-61 33-44Z"/>'
 if(/PIT|HOLE|CHASM|MAZE/.test(key))return use('spire',0,-9,.78)+use('whirl')
 if(id===11||id===10||/COBBLE|CRAWL/.test(key))return use('cave',0,0,1.1)+use(id===11?'lantern':'crystal',22,3,.72)
 return [use('spire'),use('cave'),use('crystal'),use('spire',-15,0,.8)+use('cave',8,2,.9),use('cave')+use('crystal',-22,3,.7)][id%5]
}
export function scenery(width,height,nodes){
 let ink=''
 // Faded marginalia occupy only blank paper. They never create room pins.
 let seed=37
 const roll=()=>((seed=seed*16807%2147483647)/2147483647)
 for(let x=28;x<width;x+=74)for(let y=40;y<height;y+=68){
  const a=x+roll()*39,b=y+roll()*30
  if(nodes.some(([u,v])=>Math.abs(u-a)<128&&Math.abs(v-b)<90))continue
  if(roll()<.35)ink+=use('ridge',a,b,.5+roll()*.64)
  else if(roll()<.62)for(let j=0;j<4;j++)ink+=use('pine',a+roll()*48-24,b+roll()*24,.42+roll()*.54)
  else ink+='<path d="M'+a+','+b+'q4-6 10 0q4-8 11-4 m-3 10q3-4 7 0q4-5 7-4" stroke="#614023" fill="none"/>'
 }
 return '<g opacity=".31">'+ink+'</g>'
}
