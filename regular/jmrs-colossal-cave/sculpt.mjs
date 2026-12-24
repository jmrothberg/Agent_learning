import * as T from './three.module.min.js'
import { actor } from './speakers.js'; const roleFor = kind => kind
const loader = new T.TextureLoader(),
  maps = new Map(),
  materials = new Map()
export function texture(name) {
  if (!maps.has(name)) {
    const map = loader.load(
      new URL('./art/' + name + '.png', import.meta.url).href,
    )
    map.colorSpace = T.SRGBColorSpace
    map.wrapS = map.wrapT = T.RepeatWrapping
    map.anisotropy = 8
    maps.set(name, map)
  }
  return maps.get(name)
}
export function finish(name, color = 0xffffff, bump = 0.035) {
  const key = [name, color, bump].join()
  if (!materials.has(key)) {
    const map = name ? texture(name) : null
    const metal = name === 'metal'
    materials.set(
      key,
      new T.MeshStandardMaterial({
        color,
        map,
        bumpMap: map,
        bumpScale: bump,
        roughness: metal ? 0.35 : name === 'cloth' ? 0.86 : 0.58,
        metalness: metal ? 0.4 : 0.06,
        side: T.DoubleSide,
      }),
    )
  }
  return materials.get(key)
}
const V = (...a) => new T.Vector3(...a),
  sphere = new T.SphereGeometry(1, 36, 24),
  torus = new T.TorusGeometry(1, 0.052, 10, 56)
const bronze = finish('metal', 0xffde99),
  bone = finish('', 0xe1c99e),
  black = finish('', 0x130f13)
function joint(parent, x = 0, y = 0, z = 0) {
  const j = new T.Group()
  parent.add(j)
  j.position.set(x, y, z)
  return j
}
function part(p, g, m, x = 0, y = 0, z = 0, w = 1, h = w, d = w) {
  const o = new T.Mesh(g, m)
  o.position.set(x, y, z)
  o.scale.set(w, h, d)
  o.castShadow = o.receiveShadow = true
  p.add(o)
  return o
}
const oval = (p, m, ...args) => part(p, sphere, m, ...args)
function band(p, y, w, d, mat = bronze) {
  const o = part(p, torus, mat, 0, y, 0, w, d, w)
  o.rotation.x = Math.PI / 2
  return o
}
// Swept, tapering sections for tendons, horns, locks of hair and claws.
function sweep(p, mat, points, radii, n = 18, sides = 12) {
  const curve = new T.CatmullRomCurve3(points.map((q) => V(...q)))
  const g = new T.TubeGeometry(curve, n, 1, sides, false)
  const pos = g.attributes.position
  for (let i = 0; i <= n; i++) {
    const u = i / n,
      center = curve.getPointAt(u),
      k = u * (radii.length - 1),
      j = Math.floor(k)
    const r = T.MathUtils.lerp(radii[j], radii[j + 1] ?? radii[j], k - j)
    for (let a = 0; a <= sides; a++) {
      const index = i * (sides + 1) + a,
        v = V()
          .fromBufferAttribute(pos, index)
          .sub(center)
          .multiplyScalar(r)
          .add(center)
      pos.setXYZ(index, v.x, v.y, v.z)
    }
  }
  g.computeVertexNormals()
  const obj = part(p, g, mat)
  obj.userData.unique = true
  return obj
}
function robe(p, m, profile, pleats) {
  const g = new T.LatheGeometry(
    profile.map(([x, y]) => new T.Vector2(x, y)),
    96,
  )
  const pos = g.attributes.position
  for (let j = 0; j < pos.count; j++) {
    const x = pos.getX(j),
      z = pos.getZ(j),
      y = pos.getY(j)
    const f = 1 + 0.061 * Math.sin(pleats * Math.atan2(x, z) + y * 1.3)
    pos.setXYZ(j, x * f, y, z * f * 0.79)
  }
  g.computeVertexNormals()
  const o = part(p, g, m)
  o.userData.unique = true
  return o
}
function wing(parent, s, skin, ice, ticks) {
  const hinge = joint(parent, 0.34 * s, 0.39, -0.34)
  const spars = [
    [0, 0, 0],
    [0.62, 1.04, -0.12],
    [1.35, 1.61, -0.26],
    [2.35, 1.73, -0.45],
    [3.26, 1.05, -0.75],
    [2.83, 0.33, -0.86],
    [2.14, -0.16, -1],
    [1.38, -0.46, -1.2],
    [0.46, -0.48, -1.03],
  ]
  const hub = spars[2]
  const membrane = finish('scale', ice ? 0x7eecff : 0x3b7746, 0.016)
  for (let j = 3; j < spars.length; j++) {
    const edge = spars[j],
      next = spars[j + 1] || spars[0]
    const g = new T.PlaneGeometry(1, 1, 16, 20),
      pos = g.attributes.position
    for (let n = 0; n < pos.count; n++) {
      const u = (n % 17) / 16,
        v = Math.floor(n / 17) / 20
      const pt = V(...edge)
        .lerp(V(...next), u)
        .lerp(V(...hub), 1 - v)
      pt.y += 0.17 * Math.sin(u * Math.PI) * v ** 3
      pt.z += 0.14 * Math.sin(u * Math.PI) * Math.sin(v * Math.PI)
      pos.setXYZ(n, pt.x, pt.y, pt.z)
    }
    g.computeVertexNormals()
    part(hinge, g, membrane).userData.unique = true
    sweep(hinge, skin, [hub, edge], [0.078, 0.008])
  }
  sweep(hinge, skin, spars.slice(0, 5), [0.23, 0.135, 0.125, 0.068, 0.005], 42)
  sweep(
    hinge,
    bone,
    [hub, [1.5, 1.95, -0.21], [1.42, 2.14, -0.16]],
    [0.09, 0.054, 0.001],
  )
  hinge.scale.x = s
  ticks.push((t) => {
    hinge.rotation.y = s * (0.45 + 0.33 * Math.sin(1.9 * t))
    hinge.rotation.z = s * (0.06 + 0.19 * Math.sin(1.9 * t + 0.65))
  })
}
function dragon(root, ice, ticks, skin, eye, glow) {
  const chest = joint(root, 0, 1.32, -0.24)
  oval(chest, skin, 0, 0, -0.44, 0.78, 0.75, 1.29)
  for (let j = 0; j < 10; j++)
    oval(
      chest,
      bronze,
      0,
      0.42 - j * 0.11,
      0.47 - 0.009 * j * j,
      0.48 - j * 0.014,
      0.135,
      0.23,
    )
  const neck = joint(chest, 0, 0.23, 0.02)
  sweep(
    neck,
    skin,
    [
      [0, 0, 0],
      [0, 0.34, 0.45],
      [0, 0.92, 0.51],
      [0, 1.27, 0.91],
    ],
    [0.54, 0.455, 0.335, 0.305],
    30,
    28,
  )
  for (let j = 0; j < 9; j++)
    oval(
      neck,
      bronze,
      0,
      0.16 + j * 0.13,
      0.72 + j * 0.034,
      0.35 - j * 0.015,
      0.123,
      0.16,
    )
  const skull = joint(neck, 0, 1.29, 0.96)
  const ember = ice ? 0x54d7ff : 0xff5814
  for (let n = 0; n < 7; n++) {
    const z = 0.58 - n * 0.152
    sweep(
      skull,
      skin,
      [
        [0, 0.055, z],
        [0, 0.31 + 0.032 * n, z - 0.049],
        [0, 0.35 + 0.065 * n, z - 0.25],
      ],
      [0.092, 0.067, 0.001],
      10,
    )
  }
  for (let n = 0; n < 6; n++) {
    const w = glow(skull, ember, n % 2 ? 0.15 : -0.15, -0.075, 1.09, 0.43)
    ticks.push((t) => {
      const phase = (t * 0.66 + n * 0.143) % 1
      w.position.z = 1 + phase * 1.2
      w.position.y = -0.13 + 0.42 * phase ** 2
      w.position.x = (n % 2 ? 1 : -1) * (0.15 + 0.13 * phase)
      w.scale.setScalar(0.13 + 0.42 * phase)
      w.visible = Math.sin(1.9 * t) > 0.32 && phase < 0.87
    })
  }
  oval(skull, skin, 0, 0, 0, 0.46, 0.426, 0.56)
  oval(skull, skin, 0, -0.08, 0.49, 0.341, 0.201, 0.55)
  oval(skull, skin, 0, -0.082, 0.87, 0.319, 0.163, 0.218)
  const jaw = joint(skull, 0, -0.23, 0.16)
  for (let n = 0; n < 7; n++) {
    const x = (n - 3) * 0.056
    sweep(
      jaw,
      skin,
      [
        [x, -0.081, 0.73],
        [x * 1.22, -0.27 + 0.03 * Math.abs(n - 3), 0.64],
      ],
      [0.051, 0.002],
      8,
    )
  }
  oval(jaw, skin, 0, -0.044, 0.405, 0.302, 0.105, 0.5)
  oval(jaw, finish('', 0x310c14), 0, 0.025, 0.43, 0.26, 0.057, 0.43)
  for (let k = -3; k <= 3; k++) {
    const x = k * 0.066,
      z = 0.97 - 0.07 * (k / 3) ** 2
    sweep(
      skull,
      bone,
      [
        [x, -0.19, z],
        [x, -0.275 - (Math.abs(k) === 3 ? 0.091 : 0), z - 0.015],
      ],
      [0.035, 0.002],
      8,
    )
    sweep(
      jaw,
      bone,
      [
        [x, 0.003, z - 0.149],
        [x, 0.092, z - 0.164],
      ],
      [0.032, 0.002],
      8,
    )
  }
  for (let s of [-1, 1]) {
    wing(chest, s, skin, ice, ticks)
    oval(skull, black, s * 0.15, -0.037, 1.035, 0.066, 0.05, 0.064)
    oval(skull, black, s * 0.302, 0.082, 0.374, 0.138, 0.092, 0.103)
    oval(skull, eye, s * 0.3, 0.09, 0.434, 0.093, 0.057, 0.072)
    glow(skull, ember, s * 0.307, 0.085, 0.505, 0.42)
    oval(skull, black, s * 0.3, 0.09, 0.502, 0.012, 0.047, 0.009)
    sweep(
      skull,
      skin,
      [
        [0.12 * s, 0.09, 0.59],
        [0.29 * s, 0.192, 0.42],
        [0.53 * s, 0.23, 0.01],
      ],
      [0.05, 0.108, 0.005],
    )
    sweep(
      skull,
      bone,
      [
        [s * 0.265, 0.245, 0],
        [s * 0.51, 0.52, -0.34],
        [s * 0.58, 0.86, -0.69],
        [s * 0.5, 0.99, -0.94],
      ],
      [0.15, 0.11, 0.054, 0.002],
      32,
    )
    for (let j = 0; j < 5; j++) {
      sweep(
        skull,
        skin,
        [
          [s * 0.32, 0.16 - j * 0.08, 0.08],
          [s * (0.68 - j * 0.04), 0.45 - j * 0.146, -0.54],
        ],
        [0.109, 0.003],
      )
      const z = 0.38 + j * 0.124
      sweep(
        jaw,
        bone,
        [
          [s * 0.237, 0.003, z - 0.16],
          [s * 0.224, 0.087, z - 0.17],
        ],
        [0.038, 0.002],
        8,
      )
      sweep(
        skull,
        bone,
        [
          [s * 0.255, -0.171, z],
          [s * 0.25, -0.29 - (j === 3 ? 0.11 : 0), z + 0.04],
        ],
        [0.046, 0.002],
      )
    }
    for (let b of [-1, 1]) {
      const leg = joint(chest, s * 0.55, -0.02, b * 0.73 - 0.49)
      sweep(
        leg,
        skin,
        [
          [0, 0, 0],
          [s * 0.32, -0.44, -0.15],
          [s * 0.36, -0.84, 0.08],
          [s * 0.39, -1.12, 0.34],
        ],
        [0.31, 0.27, 0.14, 0.15],
      )
      for (let n = 0; n < 4; n++) {
        const y = -0.23 - n * 0.115
        oval(
          leg,
          skin,
          s * (0.235 + n * 0.035),
          y,
          -0.055,
          0.224 - 0.018 * n,
          0.115,
          0.226 - 0.01 * n,
        )
        sweep(
          leg,
          bone,
          [
            [s * 0.37, y, -0.18],
            [s * 0.6, y + 0.16, -0.38],
          ],
          [0.062, 0.001],
          9,
        )
      }
      oval(leg, skin, s * 0.39, -1.13, 0.45, 0.21, 0.132, 0.36)
      for (let k = -1; k <= 1; k++)
        sweep(
          leg,
          bone,
          [
            [s * 0.4 + k * 0.11, -1.12, 0.62],
            [s * 0.4 + k * 0.14, -1.19, 0.87],
          ],
          [0.063, 0.002],
        )
      ticks.push((t) => (leg.rotation.x = 0.036 * Math.sin(1.9 * t + b * s)))
    }
  }
  let tail = joint(chest, 0, 0, -1.08)
  for (let j = 0; j < 19; j++) {
    tail = joint(tail, 0, 0, -0.226)
    const link = tail,
      r = 0.42 * (1 - j / 20)
    oval(link, skin, 0, 0, 0, r, r, 0.36)
    sweep(
      link,
      bone,
      [
        [0, r * 0.74, 0],
        [0, r * 1.8, -0.15],
      ],
      [r * 0.27, 0.002],
      6,
      8,
    )
    ticks.push(
      (t) => (link.rotation.y = 0.115 + 0.085 * Math.sin(t * 1.66 - j * 0.26)),
    )
  }
  ticks.push((t) => {
    chest.position.y = 1.32 + 0.043 * Math.sin(t * 1.9)
    neck.rotation.y = 0.45 * Math.sin(t * 0.84)
    neck.rotation.x = 0.19 + 0.15 * Math.cos(t * 1.9)
    skull.rotation.y = -neck.rotation.y * 1.21
    skull.rotation.z = 0.085 * Math.sin(t)
    jaw.rotation.x =
      actor() === 'dragon'
        ? 0.2 + 0.128 * Math.sin(19 * t) + 0.054 * Math.cos(12 * t)
        : 0.105 + 0.099 * Math.sin(t * 1.9)
  })
}
const hotEye = new T.MeshBasicMaterial({ color: 0xffbf4d })
const coolEye = new T.MeshBasicMaterial({ color: 0xadffff })
const iceBlue = finish('frost', 0x94eaff),
  gold = finish('', 0xe9a642),
  bark = finish('stone', 0xae7442)
function speakingJaw(p, role, ticks, y, z) {
  const jaw = joint(p, 0, y, z)
  ticks.push(
    (t) =>
      (jaw.rotation.x =
        actor() === role ? 0.13 + 0.3 * Math.abs(Math.sin(t * 11)) : 0),
  )
  return jaw
}
function forge(root, ticks, glow) {
  const core = joint(root, 0, 1.65)
  const iron = finish('metal', 0x774330)
  glow(core, 0xff5109, 0, 0, -0.32, 4)
  oval(core, hotEye, 0, 0, 0, 0.42, 0.57, 0.4)
  for (let i = 0; i < 3; i++) {
    const wheel = part(core, torus, bronze, 0, 0, 0, 0.77 + i * 0.17)
    for (let j = 0; j < 12; j++)
      oval(
        wheel,
        gold,
        Math.cos((j * Math.PI) / 6),
        Math.sin((j * Math.PI) / 6),
        0,
        0.068,
      )
    ticks.push((t) => {
      wheel.rotation.set(
        i === 0 ? 0 : 1.15,
        i === 0 ? 0 : Math.sin(t + i) * 0.55,
        t * (i === 1 ? -1 : 0.5),
      )
    })
  }
  const mask = joint(core, 0, 0.12, 0.41)
  for (const s of [-1, 1]) {
    oval(mask, iron, s * 0.22, 0.14, 0, 0.29, 0.38, 0.22)
    oval(mask, hotEye, s * 0.2, 0.08, 0.212, 0.13, 0.046, 0.042).rotation.z =
      s * 0.32
    sweep(
      mask,
      bronze,
      [
        [0, 0.14, 0.25],
        [s * 0.4, 0.32, 0.2],
        [s * 0.61, 0.69, 0],
        [s * 0.57, 1, -0.14],
      ],
      [0.065, 0.13, 0.072, 0.002],
    )
    sweep(
      mask,
      bronze,
      [
        [s * 0.42, 0.16, 0.12],
        [s * 0.34, -0.16, 0.18],
        [s * 0.13, -0.32, 0.24],
      ],
      [0.1, 0.12, 0.006],
    )
  }
  const jaw = speakingJaw(mask, 'spirit', ticks, -0.19, 0)
  oval(jaw, iron, 0, -0.14, 0.09, 0.26, 0.19, 0.2)
  for (let j = -2; j <= 2; j++)
    oval(jaw, hotEye, j * 0.063, -0.13, 0.286, 0.012, 0.081, 0.014)
  for (let i = 0; i < 24; i++) {
    const spark = glow(core, 0xff660a, 0, 0, 0, 0.21)
    ticks.push((t) =>
      spark.position.set(
        0.67 * Math.sin(i * 7 + t),
        ((t + i * 0.309) % 2.5) - 1.25,
        0.71 * Math.cos(i * 7 + t),
      ),
    )
  }
  ticks.push((t) => {
    core.position.y = 1.65 + 0.11 * Math.sin(t * 2)
    mask.rotation.y = 0.19 * Math.sin(t)
  })
}
function keeper(root, ticks, glow) {
  const owl = joint(root, 0, 1.14),
    head = joint(owl, 0, 0.7)
  const feather = finish('scale', 0x355577)
  oval(owl, feather, 0, 0, 0, 0.62, 0.9, 0.49)
  oval(head, bronze, 0, 0, 0, 0.74, 0.57, 0.54)
  for (const s of [-1, 1]) {
    sweep(
      head,
      feather,
      [
        [s * 0.1, 0.19, 0.4],
        [s * 0.53, 0.4, 0.25],
        [s * 0.82, 0.79, 0],
      ],
      [0.1, 0.2, 0.004],
    )
    oval(head, black, s * 0.32, 0.04, 0.48, 0.311, 0.31, 0.1)
    part(head, torus, gold, s * 0.32, 0.04, 0.57, 0.265)
    const eye = oval(head, hotEye, s * 0.32, 0.04, 0.57, 0.17, 0.17, 0.07)
    oval(eye, black, 0, 0, 0.74, 0.48, 0.8, 0.42)
    const wing = joint(owl, s * 0.48, 0.37)
    for (let j = 0; j < 9; j++) {
      oval(
        wing,
        j % 3 ? feather : bronze,
        s * j * 0.079,
        -0.48 + j * 0.045,
        0.22 - j * 0.052,
        0.16,
        0.69 - j * 0.025,
        0.12,
      ).rotation.z = s * (0.13 + j * 0.073)
    }
    ticks.push((t) => {
      wing.rotation.z =
        s * (0.19 + 0.12 * Math.sin(2 * t) + (actor() === 'keeper' ? 0.45 : 0))
      eye.scale.y =
        0.17 * Math.max(0.06, Math.min(1, 9 * Math.abs(Math.sin(t))))
    })
    for (let j = 0; j < 3; j++)
      oval(owl, gold, s * (0.19 + j * 0.1), -0.79, 0.21, 0.056, 0.09, 0.24)
  }
  sweep(
    speakingJaw(head, 'keeper', ticks, -0.08, 0.46),
    gold,
    [
      [0, 0, 0],
      [0, -0.08, 0.21],
      [0, -0.36, 0.28],
    ],
    [0.095, 0.14, 0.004],
  )
  part(owl, torus, gold, 0, -0.11, 0.49, 0.29)
  oval(owl, bronze, 0, -0.11, 0.49, 0.25, 0.25, 0.075)
  const hand = joint(owl, 0, -0.11, 0.58)
  oval(hand, hotEye, 0, 0.095, 0, 0.016, 0.11, 0.02)
  ticks.push((t) => {
    head.rotation.z = 0.17 * Math.sin(t)
    head.rotation.y = 0.3 * Math.sin(t * 0.7)
    owl.position.y = 1.26 + 0.11 * Math.sin(t * 2)
    hand.rotation.z = -t
  })
}
function orchard(root, ticks) {
  const trunk = joint(root, 0, 1.7)
  sweep(
    trunk,
    bark,
    [
      [0, -1.62, 0],
      [0.08, -0.72, 0],
      [-0.08, 0.31, 0],
      [0, 1, 0],
    ],
    [0.75, 0.48, 0.73, 0.52],
  )
  for (let i = 0; i < 10; i++) {
    const limb = joint(root)
    limb.rotation.y = i * 0.628
    sweep(
      limb,
      bark,
      [
        [0, 1, 0],
        [0.54, 0.36, 0],
        [1, 0.13, 0.16],
        [1.42, 0.02, 0],
      ],
      [0.26, 0.23, 0.13, 0.018],
    )
  }
  const face = joint(trunk, 0, 0.64, 0.36)
  oval(face, bark, 0, 0, 0, 0.62, 0.59, 0.42)
  oval(face, bark, 0, -0.08, 0.41, 0.14, 0.23, 0.16)
  oval(
    speakingJaw(face, 'giant', ticks, -0.3, 0),
    bark,
    0,
    -0.12,
    0.16,
    0.43,
    0.21,
    0.25,
  )
  for (const s of [-1, 1]) {
    oval(face, coolEye, s * 0.25, 0.05, 0.39, 0.11, 0.06, 0.045)
    oval(face, bark, s * 0.28, 0.18, 0.37, 0.31, 0.11, 0.14).rotation.z =
      s * 0.18
    const arm = joint(trunk, s * 0.52, 0.1)
    sweep(
      arm,
      bark,
      [
        [0, 0, 0],
        [s * 0.56, -0.33, 0],
        [s * 0.69, -1, 0.29],
      ],
      [0.33, 0.26, 0.16],
    )
    for (let j = -2; j <= 2; j++)
      sweep(
        arm,
        bark,
        [
          [s * 0.69, -0.9, 0.29],
          [s * 0.69 + j * 0.087, -1.2, 0.41],
          [s * 0.66 + j * 0.097, -1.43, 0.61],
        ],
        [0.07, 0.063, 0.014],
      )
    ticks.push(
      (t) =>
        (arm.rotation.x =
          -0.2 +
          0.15 * Math.sin(t + s) -
          (actor() === 'giant' && s === 1 ? 0.66 : 0)),
    )
    for (let j = 0; j < 4; j++) {
      const tree = joint(trunk, s * 0.21, 0.61, -0.24)
      tree.rotation.y = s * (j - 0.9) * 0.68
      sweep(
        tree,
        bark,
        [
          [0, 0, 0],
          [s * 0.48, 0.63, 0],
          [s * 1.02, 0.8, 0],
          [s * 1.32, 1.42, 0],
        ],
        [0.23, 0.15, 0.07, 0.008],
      )
      sweep(
        tree,
        bark,
        [
          [s * 0.49, 0.61, 0],
          [s * 0.57, 1.1, 0],
          [s * 0.46, 1.44, 0],
        ],
        [0.11, 0.055, 0.003],
      )
      oval(tree, iceBlue, s * 1.03, 0.64, 0, 0.105, 0.17, 0.105)
      for (let n = 0; n < 5; n++)
        oval(
          tree,
          finish('scale', 0x70c593),
          s * (1.13 + n * 0.05),
          0.98 + n * 0.088,
          0,
          0.21,
          0.057,
          0.11,
        ).rotation.z = s * (n % 2 ? 1 : -0.45)
    }
  }
  ticks.push((t) => {
    face.rotation.y = 0.22 * Math.sin(t)
    trunk.rotation.z = 0.042 * Math.sin(t * 1.5)
  })
}
function well(root, ticks, glow) {
  const bell = joint(root, 0, 1.9)
  glow(bell, 0x37ffff, 0, 0, -0.25, 3.2)
  oval(bell, iceBlue, 0, 0, 0, 0.71, 0.59, 0.67)
  band(bell, -0.15, 0.74, 0.71, coolEye)
  for (let j = 0; j < 16; j++) {
    const strand = joint(bell, 0, -0.13)
    strand.rotation.y = (j * Math.PI) / 8
    const tentacle = joint(strand, 0.58)
    sweep(
      tentacle,
      j % 2 ? iceBlue : coolEye,
      [
        [0, 0, 0],
        [0.15, -0.48, 0.12],
        [-0.04, -0.96, 0],
        [0.27, -1.42 - (j % 3) * 0.08, -0.2],
      ],
      [0.073, 0.043, 0.028, 0.002],
    )
    oval(strand, iceBlue, 0.61, 0, 0, 0.16, 0.17, 0.17)
    ticks.push((t) => (tentacle.rotation.z = 0.24 * Math.sin(t * 2 + j * 0.65)))
  }
  for (const s of [-1, 1]) {
    oval(bell, black, s * 0.24, 0.08, 0.612, 0.11, 0.133, 0.08)
    oval(bell, coolEye, s * 0.24, 0.1, 0.68, 0.054)
    for (let i = 0; i < 5; i++)
      oval(
        bell,
        iceBlue,
        s * (0.56 + i * 0.082),
        0.22 + i * 0.045,
        -i * 0.08,
        0.07,
        0.47 - i * 0.036,
        0.07,
      ).rotation.z = -s * (0.52 + i * 0.18)
  }
  oval(
    speakingJaw(bell, 'well', ticks, -0.12, 0.48),
    iceBlue,
    0,
    -0.03,
    0.22,
    0.14,
    0.064,
    0.11,
  )
  ticks.push((t) => {
    bell.position.y = 1.94 + 0.14 * Math.sin(t * 2)
    bell.scale.y = 1 + 0.074 * Math.cos(t * 2)
    bell.rotation.y = 0.22 * Math.sin(t)
  })
}
function wyrm(root, ticks, glow) {
  const scale = finish('scale', 0x75c4ef)
  const head = joint(root)
  for (let i = 0; i < 40; i++) {
    const ring = joint(root),
      r = 0.42 * (1 - i / 46)
    oval(ring, scale, 0, 0, 0, r, r, r * 1.13)
    oval(ring, iceBlue, 0, r, 0, r * 0.22, r * 0.81, r * 0.4).rotation.x = -0.55
    ticks.push((t) => {
      const a = i * 0.208 + 0.12 * Math.sin(t + i * 0.14),
        d = 1.3 + i * 0.019
      ring.position.set(
        d * Math.sin(a),
        Math.max(r, 2.33 - i * 0.144) + 0.1 * Math.sin(t + i * 0.19),
        d * Math.cos(a) - 0.8,
      )
      ring.rotation.y = Math.PI / 2 + a
      if (!i) head.position.copy(ring.position)
    })
  }
  oval(head, iceBlue, 0, 0, 0, 0.52, 0.42, 0.59)
  oval(head, scale, 0, -0.09, 0.49, 0.37, 0.21, 0.56)
  oval(
    speakingJaw(head, 'wyrm', ticks, -0.22, 0.12),
    iceBlue,
    0,
    -0.09,
    0.41,
    0.32,
    0.097,
    0.49,
  )
  for (const s of [-1, 1]) {
    oval(head, black, s * 0.324, 0.047, 0.442, 0.14, 0.084, 0.07)
    oval(head, coolEye, s * 0.324, 0.047, 0.482, 0.106, 0.046, 0.05)
    for (let j = 0; j < 6; j++)
      sweep(
        head,
        iceBlue,
        [
          [s * 0.34, 0, 0],
          [s * 0.61, 0.38 - j * 0.119, -0.29],
          [s * (0.74 + j * 0.064), 0.97 - j * 0.25, -0.79],
        ],
        [0.13, 0.11, 0.002],
      )
    const fin = joint(head, s * 0.3, -0.28, -0.39)
    for (let j = 0; j < 13; j++) {
      oval(
        fin,
        j % 3 ? scale : iceBlue,
        s * (0.58 + j * 0.062),
        0.5 - j * 0.102,
        -0.54,
        0.195,
        1.15 - j * 0.027,
        0.097,
      ).rotation.z = -s * (0.64 + j * 0.097)
    }
    ticks.push((t) => (fin.rotation.z = s * 0.21 * Math.sin(t * 1.7)))
  }
  glow(head, 0x51ffff, 0, 0, -0.4, 2)
  ticks.push((t) => (head.rotation.y = 0.24 * Math.sin(t * 1.6)))
}

export function creature(root, kind, ice, ticks, glow) {
  const role = roleFor(kind, ice)
  root.name = role
  const rig = { spirit: forge, keeper, giant: orchard, well, wyrm }[role]
  if (rig) return rig(root, ticks, glow)
  const giant = kind === 'troll',
    eye = hotEye
  if (kind === 'dragon')
    return dragon(root, false, ticks, finish('scale', 0x408d55), eye, glow)
  const skin = giant ? finish('scale', 0x93b38a, 0.018) : finish('', 0xba805e)
  const cloak = finish('cloth', 0xffaa74)
  const hair = finish('', giant ? 0x342627 : 0xddd3c0)
  const chest = joint(root, 0, 1.05, 0)
  root.scale.setScalar(giant ? 1.61 : 1.16)
  if (giant) {
    oval(chest, skin, 0, 0.05, 0, 0.6, 0.6, 0.41)
    robe(
      chest,
      cloak,
      [
        [0.56, -0.56],
        [0.52, -0.41],
        [0.46, -0.11],
      ],
      21,
    )
  } else {
    robe(
      chest,
      cloak,
      [
        [0.608, -1.01],
        [0.56, -0.92],
        [0.4, -0.48],
        [0.29, -0.09],
        [0.32, 0.16],
        [0.39, 0.34],
        [0.22, 0.47],
        [0.11, 0.54],
      ],
      22,
    )
    band(chest, -0.937, 0.582, 0.458)
    band(chest, -0.883, 0.56, 0.44)
    robe(
      chest,
      cloak,
      [
        [0.504, 0.145],
        [0.44, 0.343],
        [0.26, 0.508],
        [0.164, 0.56],
      ],
      16,
    )
    band(chest, 0.16, 0.49, 0.4)
    oval(chest, bronze, 0, 0.227, 0.363, 0.097, 0.099, 0.04)
    oval(chest, eye, 0, 0.225, 0.407, 0.041, 0.054, 0.02)
  }
  band(chest, -0.1, giant ? 0.54 : 0.31, giant ? 0.41 : 0.25)
  const head = joint(chest, 0, giant ? 0.481 : 0.586, giant ? 0.294 : 0.038)
  const face = joint(head, 0, 0, 0.036)
  face.scale.setScalar(giant ? 1.45 : 1)
  oval(face, skin, 0, 0, 0, 0.174, 0.224, 0.181)
  oval(face, skin, 0, -0.031, 0.168, giant ? 0.078 : 0.037, 0.079, 0.062)
  const jaw = joint(face, 0, -0.125, 0.102)
  oval(jaw, skin, 0, 0, 0, 0.121, 0.083, 0.104)
  oval(jaw, black, 0, 0.044, 0.089, 0.076, 0.014, 0.02)
  if (!giant) {
    oval(head, cloak, 0, 0.035, -0.078, 0.251, 0.302, 0.24)
    const hood = part(head, torus, bronze, 0, 0.025, 0.062, 0.227, 0.269, 0.251)
    hood.rotation.x = -0.18
    for (let j = -9; j <= 9; j++) {
      const x = j * 0.013
      sweep(
        jaw,
        hair,
        [
          [x, 0.01, 0.056],
          [x * 1.14, -0.087, 0.105],
          [x * 0.82, -0.23 + 0.011 * Math.abs(j), 0.154],
          [x * 0.33 + 0.019 * Math.sin(j), -0.39 + 0.015 * Math.abs(j), 0.2],
        ],
        [0.023, 0.023, 0.016, 0.001],
        15,
        7,
      )
    }
  }
  for (const s of [-1, 1]) {
    oval(face, skin, s * 0.167, -0.023, 0, 0.042, 0.083, 0.044)
    oval(face, black, s * 0.072, 0.026, 0.154, 0.042, 0.023, 0.022)
    const iris = oval(face, eye, s * 0.072, 0.027, 0.171, 0.022, 0.012, 0.012)
    oval(face, black, s * 0.072, 0.027, 0.184, 0.007, 0.009, 0.007)
    sweep(
      face,
      hair,
      [
        [s * 0.019, 0.05, 0.177],
        [s * 0.084, 0.077, 0.16],
        [s * 0.144, 0.068, 0.1],
      ],
      [0.014, 0.025, 0.004],
    )
    if (giant) {
      sweep(
        jaw,
        bone,
        [
          [s * 0.097, 0.012, 0.072],
          [s * 0.136, 0.079, 0.116],
          [s * 0.14, 0.16, 0.09],
        ],
        [0.035, 0.02, 0.001],
      )
      sweep(
        head,
        bone,
        [
          [s * 0.16, 0.18, 0],
          [s * 0.39, 0.31, -0.1],
          [s * 0.45, 0.58, -0.16],
        ],
        [0.124, 0.064, 0.002],
      )
      oval(chest, skin, s * 0.285, -0.746, 0, 0.17, 0.352, 0.207)
      oval(chest, skin, s * 0.285, -0.951, 0.101, 0.185, 0.108, 0.297)
    } else
      sweep(
        face,
        hair,
        [
          [0, -0.067, 0.208],
          [s * 0.067, -0.058, 0.193],
          [s * 0.14, -0.135, 0.152],
        ],
        [0.022, 0.029, 0.002],
      )
    const arm = joint(chest, s * (giant ? 0.49 : 0.317), 0.276, 0)
    const cloth = giant ? skin : cloak
    const w = giant ? 0.193 : 0.124
    sweep(
      arm,
      cloth,
      [
        [0, 0, 0],
        [s * 0.115, -0.174, 0],
        [s * 0.14, -0.356, 0.05],
      ],
      [w, w * 1.05, w * 0.86],
    )
    const elbow = joint(arm, s * 0.14, -0.356, 0.05)
    sweep(
      elbow,
      cloth,
      [
        [0, 0, 0],
        [0, -0.194, 0.04],
        [0, -0.349, 0.062],
      ],
      [w * 0.85, w, w * 0.81],
    )
    band(elbow, -0.288, w, w).position.z = 0.047
    const palm = joint(elbow, 0, -0.384, 0.061)
    oval(palm, skin, 0, 0, 0, 0.07, 0.091, 0.065)
    for (let n = -2; n <= 2; n++)
      sweep(
        palm,
        skin,
        [
          [n * 0.023, 0, 0.028],
          [n * 0.025, -0.078, 0.067],
          [n * 0.02, -0.115, 0.021],
        ],
        [0.019, 0.018, 0.011],
        8,
        7,
      )
    if (!giant && s === 1) {
      const staff = joint(palm)
      sweep(
        staff,
        bronze,
        [
          [0, -0.99, 0],
          [0, 0.4, 0],
          [0.025, 0.933, 0],
        ],
        [0.032, 0.025, 0.03],
      )
      part(staff, torus, bronze, 0.025, 1, 0, 0.115, 0.17, 0.112)
      oval(staff, eye, 0.025, 1, 0, 0.042, 0.086, 0.042)
      ticks.push(() => (staff.rotation.x = -elbow.rotation.x - arm.rotation.x))
    }
    ticks.push((t) => {
      iris.scale.y = 0.012 * Math.min(1, Math.abs(Math.sin(0.91 * t)) * 18)
      arm.rotation.z = s * (0.1 + 0.054 * Math.cos(1.76 * t))
      arm.rotation.x = -0.1 + 0.075 * Math.sin(t * 1.67 + s)
      elbow.rotation.x =
        (giant ? -0.49 : s === 1 ? -1.34 : -0.63) +
        0.13 * Math.sin(t * 1.52 + s) +
        (actor() === kind && s < 0 ? -0.59 : 0)
    })
  }
  ticks.push((t) => {
    chest.position.y = 1.05 + 0.017 * Math.sin(t * 2.31)
    chest.rotation.y = 0.118 * Math.sin(t * 1.12)
    head.rotation.y = 0.19 * Math.cos(t * 0.96) - chest.rotation.y
    head.rotation.x = 0.063 * Math.cos(t * 2.2)
    jaw.position.y =
      -0.125 - (actor() === kind ? 0.027 * Math.abs(Math.sin(t * 11)) : 0.002)
  })
}
