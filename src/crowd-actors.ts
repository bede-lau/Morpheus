import * as THREE from 'three';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';

/** Scene information for rendering only. Local +X is forward and +Z is up. */
export type CrowdActor = {
  kind:'case'|'basket'|'person'|'tower'|'plant';
  center:number[]; size:number[]; vx:number; stride:number;
};

function mesh(parent:THREE.Group, geometry:THREE.BufferGeometry, color:number, x:number, y:number, z:number) {
  const part=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({color,roughness:.73}));
  part.position.set(x,y,z);
  parent.add(part);
  return part;
}

function box(parent:THREE.Group, color:number, x:number,y:number,z:number, w:number,d:number,h:number, radius=.008) {
  return mesh(parent,new RoundedBoxGeometry(w,d,h,2,radius),color,x,y,z);
}

function oval(parent:THREE.Group,color:number,x:number,y:number,z:number,rx:number,ry:number,rz:number) {
  const part=mesh(parent,new THREE.SphereGeometry(1,16,12),color,x,y,z);
  part.scale.set(rx,ry,rz);
  return part;
}

function pivot(parent:THREE.Group,x:number,y:number,z:number) {
  const joint=new THREE.Group();
  joint.position.set(x,y,z);
  parent.add(joint);
  return joint;
}

// Connect elliptical cross-sections. Each ring gives height, radii and an
// optional forward offset, allowing a curved silhouette without a skin rig.
function form(parent:THREE.Group,color:number,rings:number[][]) {
  const positions:number[]=[], triangles:number[]=[], n=20;
  rings.forEach(([z,rx,ry,x=0],i)=>{
    for(let a=0;a<n;a++) {
      const t=2*Math.PI*a/n;
      positions.push(x+rx*Math.cos(t),ry*Math.sin(t),z);
      if(i) {
        const p=(i-1)*n+a,q=(i-1)*n+(a+1)%n;
        triangles.push(p,q,p+n,p+n,q,q+n);
      }
    }
  });
  const end=(rings.length-1)*n;
  for(let i=1;i<n-1;i++)triangles.push(0,i+1,i,end,end+i,end+i+1);
  const geometry=new THREE.BufferGeometry();
  geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
  geometry.setIndex(triangles);
  geometry.computeVertexNormals();
  return mesh(parent,geometry,color,0,0,0);
}

function walker(root:THREE.Group,variant:number) {
  const shirt=variant?0x117870:0xb9642c, rib=variant?0x09574e:0x844220;
  const skin=variant?0xb37652:0xe0a47b, hair=variant?0x251c1b:0x4a3227;
  const jeans=variant?0x26354b:0x294757;
  const body=pivot(root,0,0,0);
  form(body,jeans,[[.81,.07,.105],[.86,.115,.14,-.016],[.97,.105,.135]]);
  form(body,shirt,[[.93,.108,.142],[.99,.115,.151],[1.12,.104,.128],
    [1.29,.119,.144,.007],[1.375,.104,.158],[1.41,.076,.135],[1.445,.06,.061]]);
  form(body,rib,[[.922,.11,.145],[.956,.115,.151]]);
  oval(body,skin,.013,0,1.464,.057,.058,.094);
  oval(body,rib,.002,0,1.432,.08,.09,.03);
  const head=pivot(body,.023,0,1.485);
  form(head,skin,[[.004,.038,.038,.048],[.045,.071,.067,.026],
    [.115,.094,.081,.009],[.176,.084,.078,.004],[.212,.05,.051]]);
  oval(head,skin,.101,0,.094,.018,.016,.024);
  oval(head,hair,-.027,0,.139,.091,.09,.106);
  oval(head,hair,.025,0,.197,.084,.088,.055);
  if(variant)oval(head,hair,-.115,0,.157,.044,.055,.052);
  const limbs=[-1,1].map(side=>{
    oval(head,skin,-.006,side*.079,.092,.019,.014,.025);
    oval(head,0x291e1c,.088,side*.04,.117,.006,.005,.006);
    const arm=pivot(body,0,side*.14,1.353);
    form(arm,shirt,[[-.535,.036,.032,.043],[-.38,.045,.038,.008],
      [-.30,.049,.043,-.008],[-.12,.062,.051],[0,.06,.052],[.035,.034,.029]]);
    oval(arm,rib,.043,0,-.535,.037,.033,.031);
    oval(arm,skin,.052,0,-.612,.037,.027,.078);
    oval(arm,skin,.08,-side*.013,-.593,.016,.017,.037);
    const hip=pivot(body,0,side*.075,.879);
    const knee=pivot(hip,0,0,-.41);
    const ankle=pivot(knee,0,0,-.41);
    form(hip,jeans,[[-.43,.059,.055],[-.36,.064,.058],[-.15,.078,.068],[0,.089,.071]]);
    form(knee,jeans,[[-.389,.047,.045],[-.29,.051,.047],[-.145,.064,.055,-.009],
      [-.045,.058,.055],[.018,.06,.056]]);
    oval(ankle,0xede4cc,.023,0,-.013,.1,.048,.039);
    oval(ankle,0xe5d3b0,-.014,0,.008,.057,.049,.047);
    box(ankle,0x323637,.022,0,-.053,.205,.098,.024,.011);
    return {side,arm,hip,knee,ankle};
  });
  let direction=1;
  return ({vx,stride}:CrowdActor)=>{
    if(vx)direction=Math.sign(vx);
    root.rotation.z=direction<0?Math.PI:0;
    const cycle=stride/.25;
    const phase=cycle*Math.PI*2;
    const moving=Math.min(1,Math.abs(vx)/.22);
    body.position.z=-.006*moving*Math.sin(phase)**2;
    body.position.y=.003*moving*Math.sin(phase);
    for(const {side,arm,hip,knee,ankle} of limbs) {
      // Hold the stance foot in place, then lift the toe through swing.
      const p=(cycle+(side<0?.5:0))%1;
      const swing=Math.max(0,(p-.5)*2);
      const lift=Math.sin(Math.PI*swing)*moving;
      const foot=-.025+moving*(p<.5?.0625-.25*p:-.0625*Math.cos(swing*Math.PI));
      // Short shuffling steps keep even the bent knee inside the moving
      // collision envelope in this narrow aisle.
      const drop=.879+body.position.z-.065-.014*lift;
      const bend=Math.acos(Math.min(1,Math.hypot(drop,foot)/.82));
      hip.rotation.y=-Math.atan2(foot,drop)-bend;
      knee.rotation.y=2*bend;
      ankle.rotation.y=-hip.rotation.y-knee.rotation.y;
      arm.rotation.y=side*.11*moving*Math.cos(phase);
    }
  };
}

function plant(root:THREE.Group) {
  // Wheeled dolly, terracotta pot and a single dense, upright crown.
  box(root,0x464442,0,0,.08,.328,.368,.048,.018);
  form(root,0xad5636,[[.104,.115,.125],[.41,.147,.165],
    [.412,.161,.178],[.47,.161,.178]]);
  oval(root,0x483628,0,0,.47,.146,.163,.004);
  form(root,0x564a27,[[.47,.031,.031],[.71,.025,.025],[1.37,.014,.014]]);
  const greens=[0x477433,0x1d5330,0x73954d,0x2f6437,0x588344];
  for(let i=0;i<32;i++) {
    // Overlap the leaf bases with the stem, then spiral toward the tip.
    const angle=i*2.4;
    const tilt=.64+.09*Math.sin(i*1.7)-.24*Math.max(0,(i-25)/6);
    const radial=.097*Math.sin(tilt);
    const leaf=oval(root,greens[i%greens.length],radial*Math.cos(angle),
      radial*Math.sin(angle),.58+i*.024,.028,.066,.126);
    leaf.rotation.set(0,tilt,angle,'ZYX');
  }
}

function rolling(root:THREE.Group,kind:Exclude<CrowdActor['kind'],'person'>) {
  const dark=0x242e38;
  const [axle,track]=(kind==='tower'||kind==='plant')?[.122,.142]:kind==='basket'?[.078,.078]:[.09,.082];
  if(kind==='plant') {
    plant(root);
  } else if(kind==='tower') {
    // Two flush doors and inset pulls, inside the 34 x 39 x 174 cm envelope.
    box(root,0x595957,0,.015,.90,.34,.36,1.68,.009);
    for(const z of [.485,1.315]) {
      box(root,0xd1c9b8,0,-.174,z,.326,.02,.82,.005);
      box(root,dark,0,-.189,z+.30,.132,.012,.026,.005);
    }
  } else if(kind==='basket') {
    form(root,0xd9ad67,[[.059,.115,.115],[.425,.145,.145],[.469,.147,.147]]);
    for(let i=0;i<12;i++) {
      const r=.115+i*.0028;
      mesh(root,new THREE.TorusGeometry(r,.004,6,28),0x99612e,0,0,.076+i*.033);
    }
    mesh(root,new THREE.TorusGeometry(.142,.008,8,32),0x6c452d,0,0,.462);
    oval(root,0x80572b,0,0,.469,.138,.138,.001);
  } else {
    box(root,0x31457b,0,0,.304,.259,.216,.494,.038);
    box(root,dark,0,0,.304,.26,.021,.495,.008);
    for(let i=-2;i<=2;i++)box(root,0x445b93,i*.043,-.108,.305,.022,.017,.41);
    box(root,0xe2a94f,.055,-.116,.425,.078,.006,.041);
    for(const x of [-.064,.064])box(root,0x9eacb7,x,0,.57,.014,.019,.065);
    box(root,dark,0,0,.597,.16,.038,.026);
  }
  const wheels:THREE.Mesh[]=[];
  for(const sx of [-1,1])for(const sy of [-1,1]) {
    const x=sx*axle,y=sy*track;
    box(root,dark,x,y,.055,.031,.028,.044);
    wheels.push(mesh(root,new THREE.CylinderGeometry(.03,.03,.028,14),dark,x,y,.03));
  }
  return ({stride}:CrowdActor)=>{
    for(const wheel of wheels)wheel.rotation.y=stride/.03;
  };
}

export function crowdActor(kind:CrowdActor['kind'],variant:number) {
  const group=new THREE.Group();
  const animate=kind==='person'?walker(group,variant):rolling(group,kind);
  return {group,update(actor:CrowdActor){
    group.position.fromArray(actor.center);
    group.position.z-=actor.size[2]/2;
    animate(actor);
  }};
}
