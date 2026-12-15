import * as THREE from 'three'
import RAPIER from '@dimforge/rapier3d-compat'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'

const status = document.querySelector('#status')
async function start() {
  await RAPIER.init()
  const world = new RAPIER.World({x:0,y:-14,z:0})
  const renderer = new THREE.WebGLRenderer({antialias:true,alpha:true})
  document.body.appendChild(renderer.domElement)
  renderer.setPixelRatio(Math.min(devicePixelRatio,2))
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.PCFSoftShadowMap
  const scene = new THREE.Scene()
  const camera = new THREE.PerspectiveCamera(38,1,.1,100)
  const controls = new OrbitControls(camera,renderer.domElement)
  controls.enablePan = false
  controls.maxPolarAngle = 1.4
  controls.minDistance=7
  controls.maxDistance=38
  function resize(){
    camera.aspect=innerWidth/innerHeight
    camera.position.set(7,12,11).multiplyScalar(Math.max(1,.92/camera.aspect))
    camera.updateProjectionMatrix()
    renderer.setSize(innerWidth,innerHeight)
    controls.update()
  }
  resize()
  addEventListener('resize',resize)
  scene.add(new THREE.HemisphereLight(0xd5edff,0x49748b,1.65))
  const sun=new THREE.DirectionalLight(0xfff1ca,3.1)
  sun.position.set(-4,10,4)
  sun.castShadow=true
  sun.shadow.mapSize.set(2048,2048)
  Object.assign(sun.shadow.camera,{left:-7,right:7,top:7,bottom:-7})
  sun.shadow.normalBias=.015
  scene.add(sun)
  function mesh(geometry,color){
    const m=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({color,roughness:.35,metalness:.18}))
    m.castShadow=m.receiveShadow=true
    scene.add(m)
    return m
  }
  mesh(new THREE.CylinderGeometry(4.5,4.35,.56,96),0x235064).position.y=-.28
  world.createCollider(RAPIER.ColliderDesc.cylinder(.28,4.5).setTranslation(0,-.28,0))
  for(const r of [1.3,2.5,3.72,4.33]){
    const ring=mesh(new THREE.TorusGeometry(r,.013,6,128),0x78acaa)
    ring.rotation.x=Math.PI/2
    ring.position.y=.012
  }
  for(let i=0;i<48;i++){
    const a=i*Math.PI/24,x=4.42*Math.sin(a),z=4.42*Math.cos(a)
    const wall=mesh(new THREE.BoxGeometry(.535,.38,.14),i%4===0?0xffb24b:0x478693)
    wall.position.set(x,.18,z)
    wall.rotation.y=a
    world.createCollider(RAPIER.ColliderDesc.cuboid(.3,2,.08).setTranslation(x,2,z)
      .setRotation({x:0,y:Math.sin(a/2),z:0,w:Math.cos(a/2)}))
  }
  let mixer
  if(STUDIO_MODEL){
    const bytes=Uint8Array.from(atob(STUDIO_MODEL),c=>c.charCodeAt(0))
    const gltf=await new GLTFLoader().parseAsync(bytes.buffer,'')
    const model=gltf.scene
    const bounds=new THREE.Box3().setFromObject(model)
    const size=bounds.getSize(new THREE.Vector3())
    const scale=2.4/Math.max(size.x,size.y,size.z,.0001)
    const center=bounds.getCenter(new THREE.Vector3())
    model.scale.multiplyScalar(scale)
    model.position.sub(new THREE.Vector3(center.x,bounds.min.y,center.z).multiplyScalar(scale))
    scene.add(model)
    if(gltf.animations.length){
      mixer=new THREE.AnimationMixer(model)
      mixer.clipAction(gltf.animations[0]).play()
    }
  } else {
    const knot=mesh(new THREE.TorusKnotGeometry(.67,.22,160,24),0xff9c55)
    knot.position.y=1.1
  }
  world.createCollider(RAPIER.ColliderDesc.cylinder(1.5,1.28).setTranslation(0,1.5,0))
  const colors=[0x83e8c4,0xff916f,0xffd575,0x7fafff,0xe4ece1]
  const balls=Array.from({length:28},(_,i)=>{
    const ball=mesh(new THREE.SphereGeometry(.29,32,20),colors[i%colors.length])
    const body=world.createRigidBody(RAPIER.RigidBodyDesc.dynamic().setLinearDamping(.15).setCcdEnabled(true))
    world.createCollider(RAPIER.ColliderDesc.ball(.29).setRestitution(.7),body)
    return {ball,body}
  })
  function reset(){
    balls.forEach(({body},i)=>{
      const a=i*2.4,r=1.8+(i%4)*.61
      body.setTranslation({x:r*Math.sin(a),y:.6+i*.13,z:r*Math.cos(a)},true)
      body.setLinvel({x:2*Math.cos(a),y:0,z:-2*Math.sin(a)},true)
      body.setAngvel({x:0,y:0,z:0},true)
    })
  }
  reset()
  document.querySelector('#reset').onclick=reset
  let down
  const canvas=renderer.domElement
  canvas.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY]})
  canvas.addEventListener('pointerup',e=>{
    if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>6)return
    const ray=new THREE.Raycaster()
    ray.setFromCamera({x:2*e.clientX/innerWidth-1,y:1-2*e.clientY/innerHeight},camera)
    const point=ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0,1,0),0),new THREE.Vector3())
    if(!point)return
    for(const {body} of balls){
      const p=body.translation(),x=p.x-point.x,z=p.z-point.z,k=.85/(1+x*x+z*z)
      body.applyImpulse({x:x*k,y:k*.43,z:z*k},true)
    }
  })
  status.textContent='Tap to ripple · Drag to orbit · Pinch to zoom'
  let last=performance.now(),carry=0
  renderer.setAnimationLoop(now=>{
    const dt=Math.min(.1,(now-last)/1000)
    last=now
    carry+=dt
    while(carry>=1/60){world.step();carry-=1/60}
    for(const {ball,body} of balls)ball.position.copy(body.translation())
    mixer?.update(dt)
    renderer.render(scene,camera)
  })
}
start().catch(e=>{status.textContent='Scene unavailable — '+e.message;console.error(e)})
