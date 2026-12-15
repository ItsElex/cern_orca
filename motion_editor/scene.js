import * as T from './lib/three.js'
import {OrbitControls} from './lib/OrbitControls.js'

const vec = a => new T.Vector3(...a)

export async function makeView(model, element) {
  const renderer = new T.WebGLRenderer({antialias:true, alpha:true})
  const bytes = await (await fetch('/geometry')).arrayBuffer()
  renderer.setPixelRatio(Math.min(2, devicePixelRatio))
  element.append(renderer.domElement)
  const scene = new T.Scene()
  const camera = new T.PerspectiveCamera(36, 1, .003, 14)
  camera.up.set(0,0,1)
  const controls = new OrbitControls(camera, renderer.domElement)
  controls.minDistance=.07
  controls.maxDistance=4
  const render = () => renderer.render(scene,camera)
  controls.addEventListener('change',render)
  scene.add(new T.HemisphereLight(0xffffff,0xabb9cb,1.8))
  for (const [pos,power] of [[[2,1,5],2.1],[[-3,-2,2],1.3]]) {
    const light=new T.DirectionalLight(0xffffff,power)
    light.position.set(...pos)
    scene.add(light)
  }

  // At zero pose every hinge shares the model's axes, translated to its pivot.
  const nodes = [], pivots = model.joints.map(j=>vec(j.pivot))
  const axes = model.joints.map(j=>vec(j.axis))
  const origin = i => pivots[i] || new T.Vector3()
  for (const [i,j] of model.joints.entries()) {
    const node=new T.Group()
    node.position.copy(pivots[i]).sub(origin(j.parent))
    ;(nodes[j.parent] || scene).add(node)
    nodes.push(node)
  }
  // Rigid-object transforms are streamed in model body order for physics playback.
  const bodies={}
  function setBody(node,xyz,q){
    node.position.fromArray(xyz)
    node.quaternion.set(q[1],q[2],q[3],q[0])
  }
  for(const [id,b] of Object.entries(model.bodies)){
    const node=new T.Group()
    setBody(node,b.xyz,b.quat)
    scene.add(node)
    bodies[id]=node
  }
  for(const s of model.shapes) {
    const [x,y,z]=s.size
    let geo
    switch(s.type) {
      case 7:
        geo=new T.BufferGeometry()
        geo.setAttribute('position',new T.BufferAttribute(new Float32Array(bytes,s.offset,s.vertices*3),3))
        geo.setIndex(new T.BufferAttribute(new Uint32Array(bytes,s.offset+s.vertices*12,s.indices),1))
        geo.computeVertexNormals()
        break
      case 6: geo=new T.BoxGeometry(2*x,2*y,2*z);break
      case 5: geo=new T.CylinderGeometry(x,x,2*y,48).rotateX(Math.PI/2);break
      case 3: geo=new T.CapsuleGeometry(x,2*y,8,24).rotateX(Math.PI/2);break
      default: continue
    }
    const color=new T.Color(...s.color).convertSRGBToLinear()
    if(s.name==='cobot_table') color.set(0xb9c2ca)
    if(s.name==='rj45_switch_chassis_vis') color.set(0x38414b)
    if(s.name==='rj45_switch_shields_vis') color.set(0xaab4bd)
    const mesh=new T.Mesh(geo,new T.MeshStandardMaterial({color,roughness:.65,metalness:.12}))
    mesh.position.copy(vec(s.xyz)).sub(origin(s.parent))
    mesh.quaternion.setFromRotationMatrix(new T.Matrix4().setFromMatrix3(new T.Matrix3().set(...s.rotation)))
    if(s.body)bodies[s.body].attach(mesh)
    else (nodes[s.parent] || scene).add(mesh)
  }
  const line = new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({color:0x155eee,depthTest:false}))
  line.renderOrder=10
  line.visible=false
  scene.add(line)
  const pose = q => nodes.forEach((n,i)=>n.quaternion.setFromAxisAngle(axes[i],q[i]))
  const wrist = () => nodes[6].getWorldPosition(new T.Vector3())
  let preset='Workbench', key='cut'
  const table=model.table
  const stations={cut:[.51,.07,.19],screw:[.3,.085,.14],drill:[.22,.3,.14],bottle:[0,-.17,.23],rj45:[-.04,.228,.14],rj45_frontal:[-.04,.228,.14],thumbs_up:[.16,.04,.32]}
  function focus(name,task) {
    preset=name
    key=task
    const target=vec([.35,0,table+.28])
    const offset=vec([-.72,1.22,.69]).multiplyScalar(Math.max(1,1.1/camera.aspect))
    if(name==='Station'){
      target.set(...stations[key]); target.z+=table
      if(key==='rj45'||key==='rj45_frontal')offset.set(-.19,-.15,.085)
      else offset.set(.19,.44,.21)
    } else if(name==='Hand'){
      target.copy(wrist());offset.set(.21,.32,.11)
    } else if(name==='Top') offset.set(0,.001,1.65)
    else if(name==='Side') offset.set(1.62,0,.05)
    controls.target.copy(target)
    camera.position.copy(target).add(offset)
    controls.update()
    render()
  }
  new ResizeObserver(()=>{
    const {clientWidth:w,clientHeight:h}=element
    camera.aspect=w/h
    camera.updateProjectionMatrix()
    renderer.setSize(w,h)
    focus(preset,key)
  }).observe(element)
  return {
    focus,
    show(q,transforms){
      Object.entries(bodies).forEach(([id,node],i)=>{
        const b=model.bodies[id]
        if(transforms)setBody(node,transforms[i],transforms[i].slice(3))
        else setBody(node,b.xyz,b.quat)
      })
      pose(q)
      if(preset==='Hand'){
        const target=wrist()
        camera.position.add(target.clone().sub(controls.target))
        controls.target.copy(target)
        controls.update()
      }
      render()
    },
    path(points,visible){
      line.visible=visible
      if(visible){
        line.geometry.dispose()
        line.geometry=new T.BufferGeometry().setFromPoints(points.map(q=>{pose(q);return wrist()}))
      }
    }
  }
}
