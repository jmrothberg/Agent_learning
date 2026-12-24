"""Blender source for the well house and expedition equipment. Z up, front -Y."""
import bpy,bmesh,random,json,math,os
from mathutils import Vector,Matrix,Euler
from math import sin,cos,pi
random.seed(30)
bpy.ops.wm.read_factory_settings(use_empty=True)
meshes={};mats={}
def model(n):
 global bm,name
 bm=bmesh.new();name=n
def piece(kind,c,s,color,rot=(0,0,0),n=12,taper=1):
 if kind=='box': vs=bmesh.ops.create_cube(bm,size=2)['verts']
 elif kind=='ball':vs=bmesh.ops.create_icosphere(bm,subdivisions=2,radius=1)['verts']
 else:vs=bmesh.ops.create_cone(bm,cap_ends=True,cap_tris=False,segments=n,radius1=1,radius2=taper,depth=2)['verts']
 m=Matrix.Translation(c)@(rot if isinstance(rot,Matrix) else Euler(rot).to_matrix()).to_4x4()@Matrix.Diagonal((*s,1))
 bmesh.ops.transform(bm,matrix=m,verts=vs)
 if color not in mats:
  a=bpy.data.materials.new(color);a.diffuse_color=(*[int(color[i:i+2],16)/255 for i in (0,2,4)],1);mats[color]=a
 for v in vs:
  for f in v.link_faces:f.material_index=list(mats).index(color)
def box(c,s,col,r=(0,0,0)):piece('box',c,[v*.5 for v in s],col,r)
def orb(c,s,col):piece('ball',c,s,col)
def rod(a,b,r,col,n=10,t=1):
 a,b=Vector(a),Vector(b);d=b-a
 piece('tube',(a+b)/2,(r,r,d.length/2),col,d.to_track_quat('Z','Y').to_matrix(),n,t)
def hoop(c,r,w,col,vertical=False):
 for i in range(24):
  def p(k):
   a=k*pi/12;return (c[0]+r*cos(a),c[1]+(0 if vertical else r*sin(a)),c[2]+(r*sin(a) if vertical else 0))
  rod(p(i),p(i+1),w,col,6)
def finish():
 m=bpy.data.meshes.new(name);bm.to_mesh(m);bm.free()
 for a in mats.values():m.materials.append(a)
 o=bpy.data.objects.new(name,m);bpy.context.collection.objects.link(o);o.location.x=16*len(meshes)
 m.calc_loop_triangles()
 meshes[name]=[[[round(v.co.x,4),round(v.co.z,4),round(-v.co.y,4)] for v in m.vertices],[[*f.vertices,m.materials[f.material_index].name] for f in m.loop_triangles]]
oak='643824';dark='38212a';edge='a56739';iron='293039';gold='db933b';shine='ffdd84';fire='fff1a6'
model('house')
# Masonry courses and deep window recesses
for i in range(18):
 z=.14+i*.255
 for j in range(-6,7):
  x=(j+.5*(i%2))*.69
  if abs(x)>4.4:continue
  col=random.choice(['aa5134','94432f','bf6243','d28253','9e513b','9c4434'])
  for y in [0,7]:
   if not y and (abs(x)<1.32 and z<3.17 or abs(abs(x)-2.84)<.84 and 1.22<z<3.0):continue
   box((x,y,z),(.682,.39+random.random()*.05,.246),col)
for side in [-1,1]:
 x=side*4.42
 box((x,3.5,2.27),(.32,7,4.55),'934736')
 for j in range(4):box((x,j*2.33,2.3),(.49,.42,4.6),oak)
 for u in [1.22,2.01,3.69,4.37]:box((side*u,0,2.28),(.23,.7,4.56),oak)
 for u in [1.14,3.04]:box((side*2.86,0,u),(2,.8,.21),edge)
 box((side*2.86,0,2.1),(1.65,.14,1.87),fire)
 for u in [-.44,0,.44]:box((side*2.86+u,0,2.1),(.07,.47,1.83),dark)
 for u in [1.7,2.37]:box((side*2.86,0,u),(1.72,.46,.07),dark)
 for j in range(10):
  x=side*(.27+j*.52)
  for k in range(10):
   box((x,k*.94-.76,7.53-abs(x)*.595),(.75,.933,.16),random.choice(['35404a','384553','263548','526171','445360']),(0,side*.54,0))
 for y in [-1.29,7.95]:rod((0,y,7.61),(side*5.35,y,4.39),.21,oak,8)
 for j in range(10):box((side*(j*.42+.24),0,4.48+(2.9-j*.27)/2),(.425,.27,2.9-j*.27),edge if j%2 else oak)
 for j in [0,2.3,4.6,7]:
  rod((0,j,7.2),(side*4.7,j,4.35),.16,dark)
  box((0,j,4.42),(9.9,.4,.28),oak)
 box((side*4.45,3.4,4.5),(.31,9.1,.36),edge)
for i in range(22):box((0,.17+i*.31,.032),(8.85,.3,.064),random.choice([oak,edge,'8d5033']))
box((0,0,3.18),(3,.7,.28),dark)
box((0,-.06,5.74),(.24,.44,3.1),dark)
for r,c in [(.79,oak),(.62,fire)]:
 rod((0,-.48,5.59),(0,-.24,5.59),r,c,24)
hoop((0,-.51,5.59),.65,.09,edge,True)
for a in [0,pi/2,pi/4,-pi/4]:box((0,-.54,5.59),(1.4,.09,.068),oak,(0,a,0))
box((2.8,4,6.72),(1.16,1.25,4.1),'8b4835')
for z in [8.35,8.75]:box((2.8,4,z),(1.44,1.48,.2),dark)
for i in range(3):box((0,-.32-.32*i,.05-i*.03),(2.68,.38,.12),'7a7060')
finish()
model('table')
for j in range(6):box((0,-.48+j*.19,.84),(4.4,.18,.15),[oak,edge,'985736'][j%3])
for x in [-2,2]:
 for y in [-.4,.4]:box((x,y,.42),(.17,.17,.84),oak)
finish()
model('lamp')
for z,r,c,h,t in [(.05,.21,iron,.1,1.15),(.13,.23,gold,.07,.78),(.2,.15,oak,.09,1),(.41,.135,fire,.4,1.12),(.63,.21,gold,.1,.62),(.73,.13,iron,.1,.84),(.795,.14,gold,.03,.92)]:
 rod((0,0,z-h/2),(0,0,z+h/2),r,c,20,t)
for i in range(6):
 x,y=.168*cos(i*pi/3),.168*sin(i*pi/3);rod((x,y,.15),(x,y,.65),.014,iron)
hoop((0,0,.87),.156,.019,gold,True);finish()
model('keys')
hoop((0,0,.19),.17,.025,shine,True)
for k in range(3):
 x=.11*(k-1);y=k*.05
 rod((x,y,.1),(x*2,y,-.33),.033,gold)
 for z in [-.22,-.32]:box((2*x+.04,y,z),(.15,.06,.055),shine)
finish()
model('cage')
for z in [.03,.64]:rod((0,0,z-.03),(0,0,z+.03),.37,edge,20)
for i in range(16):
 x,y=.34*cos(i*pi/8),.34*sin(i*pi/8)
 rod((x,y,.03),(x,y,.66),.015,gold);rod((x,y,.66),(0,0,.92),.015,gold)
hoop((0,0,.97),.07,.016,shine,True);finish()
model('bottle')
for z,r,h,t,c in [(.03,.16,.39,1,'17706c'),(.42,.16,.12,.37,'319893'),(.54,.063,.18,1,'3e9990'),(.72,.07,.064,1,edge)]:rod((0,0,z),(0,0,z+h),r,c,18,t)
finish()
model('food')
orb((0,0,.12),(.39,.21,.145),'cc712e')
for x in [-.16,0,.16]:orb((x,0,.23),(.03,.123,.028),shine)
finish()
model('grate')
for i in range(-5,6):
 for a in [0,pi/2]:box((i*.244 if not a else 0,0 if not a else i*.244,.05),(.066,2.54,.12),iron,(0,0,a))
for a in [-1,1]:
 box((a*1.3,0,0),(.18,2.76,.2),iron);box((0,a*1.3,0),(2.76,.18,.2),iron)
box((0,-1.18,.18),(.47,.28,.24),gold);finish()
model('bird')
orb((0,0,.36),(.18,.28,.22),'f6a335');orb((0,-.16,.55),(.17,.17,.17),'0c8897')
rod((0,-.28,.55),(0,-.51,.5),.078,shine,6,.03)
for s in [-1,1]:
 orb((s*.11,-.277,.58),(.039,.039,.039),iron);rod((s*.06,.12,.36),(s*.11,.53,.17),.085,'147f98',6,.12)
finish()
model('rod')
rod((0,0,0),(0,0,1.85),.051,iron)
for z in [.16,1.64,1.79]:rod((0,0,z),(0,0,z+.04),.063,gold)
orb((0,0,1.88),(.125,)*3,'df4930');finish()
model('fir')
rod((0,0,0),(0,0,8),.28,oak,9,.1)
for i in range(7):
 for k in range(8):
  a=(k+i*.36)*pi/4;r=(2.23-i*.24)*random.uniform(.81,1.1);z=2.4+i*.89
  rod((cos(a)*r*.61,sin(a)*r*.61,z-.78),(0,0,z+1.94),r*.46,random.choice(['123634','16483c','2f5c3b','376d46','22503a']),6,.01)
finish()
model('stone')
vs=bmesh.ops.create_icosphere(bm,subdivisions=2,radius=1)['verts']
for v in vs:
 v.co*=random.uniform(.86,1.08);v.co.z=min(.72,v.co.z)
finish()
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath('JMRs-colossal-cave.blend'))
with open('site/forge.json','w') as f:json.dump(meshes,f,separators=(',',':'))
