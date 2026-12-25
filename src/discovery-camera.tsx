import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { cameraRows, decisionAt, statusBuckets, visibilityLabel, type CameraTrace, type Decision, type Estimate, type Visibility } from './discovery-player';

const tone:Record<Visibility,string>={visible:'#0a6640',occluded:'#8f5200',lost:'#a32411',blackout:'#15171c',unknown:'#535863'};
const estimateTone:Record<Estimate['state'],string>={tracked:'#0a6640',coasting:'#8f5200',unseen:'#a32411',lost:'#15171c'};
const phases:Record<string,string>={search:'Searching',validate:'Checking unseen starts',reuse:'Reusing the skill library',policy:'Following the policy'};

type Depth={width:number;height:number;mm:Uint16Array};

async function readDepth(url:string,signal:AbortSignal):Promise<Depth>{
  const reply=await fetch(url,{signal});
  if(!reply.ok)throw new Error('Depth frame unavailable');
  const bytes=new Uint8Array(await reply.arrayBuffer()), view=new DataView(bytes.buffer);
  const width=view.getUint32(16),height=view.getUint32(20);
  if(view.getUint32(0)!==0x89504e47||bytes[24]!==16||bytes[25]!==0||bytes[28]!==0)
    throw new Error('Expected a 16-bit grayscale depth PNG');
  const compressed=new Uint8Array(bytes.length);
  let size=0;
  for(let offset=8;offset+12<=bytes.length;){
    const length=view.getUint32(offset), tag=view.getUint32(offset+4), end=offset+12+length;
    if(end>bytes.length)throw new Error('Truncated depth PNG');
    if(tag===0x49444154){compressed.set(bytes.subarray(offset+8,end-4),size);size+=length;}
    offset=end;
  }
  const stream=new Blob([compressed.slice(0,size)]).stream().pipeThrough(new DecompressionStream('deflate'));
  const rows=new Uint8Array(await new Response(stream).arrayBuffer());
  const stride=width*2+1;
  if(rows.length!==stride*height)throw new Error('Invalid depth rows');
  const mm=new Uint16Array(width*height);
  for(let y=0;y<height;y++){
    if(rows[y*stride]!==0)throw new Error('Unexpected depth row filter');
    for(let x=0;x<width;x++){
      const i=y*stride+x*2+1;
      mm[y*width+x]=rows[i]*256+rows[i+1];
    }
  }
  return {width,height,mm};
}

function DepthFeed({url,time,depth,failed}:{url:string;time:number;depth?:Depth;failed:boolean}){
  const canvas=useRef<HTMLCanvasElement>(null);
  const [pixel,setPixel]=useState<[number,number]>();
  useEffect(()=>{
    if(!depth||!canvas.current)return;
    const ctx=canvas.current.getContext('2d');
    if(!ctx)return;
    const pixels=ctx.createImageData(depth.width,depth.height);
    depth.mm.forEach((mm,i)=>{
      const value=mm?Math.round(48+207*(1-Math.max(0,Math.min(1,(mm-100)/3900)))):0;
      pixels.data.set([value,value,value,255],i*4);
    });
    ctx.putImageData(pixels,0,0);
  },[depth]);
  if(!depth)return <p className="discover-feed-empty">{failed?'Depth frame unavailable.':'Loading raw depth…'}</p>;
  const [x,y]=pixel??[Math.floor(depth.width/2),Math.floor(depth.height/2)];
  const mm=depth.mm[y*depth.width+x];
  return <>
    <canvas ref={canvas} width={depth.width} height={depth.height} role="img" aria-label="Raw camera depth in millimeters"
      data-channel="depth" data-src={url} data-decision-time={time}
      onPointerMove={event=>{
        const bounds=event.currentTarget.getBoundingClientRect();
        setPixel([Math.max(0,Math.min(depth.width-1,Math.floor((event.clientX-bounds.left)*depth.width/bounds.width))),
          Math.max(0,Math.min(depth.height-1,Math.floor((event.clientY-bounds.top)*depth.height/bounds.height)))]);
      }}/>
    <output className="discover-depth-scale">Raw depth (mm) · 100 near / 4000 far · 0 invalid · ({x}, {y}): {mm} mm</output>
  </>;
}

/** First-person camera feed for a run, kept on the stored frame the playhead is at or after. */
export function CameraFeed({trace,time,onScrub}:{trace:CameraTrace;time:number;onScrub:(time:number)=>void}){
  const [open,setOpen]=useState(true);
  const [channel,setChannel]=useState<'image'|'depth'>('image');
  const [checked,setChecked]=useState<Record<string,boolean>>({});
  const [depthFrame,setDepthFrame]=useState<{url:string;value?:Depth}>();
  const blindDepths=JSON.stringify(trace.decisions.filter(d=>d.status==='lost'||trace.blind&&d.status!=='visible').map(d=>d.depth));
  useEffect(()=>{
    const controller=new AbortController();
    const urls:string[]=JSON.parse(blindDepths);
    setChecked({});
    void (async()=>{
      for(const url of urls){
        if(controller.signal.aborted)return;
        try{
          const depth=await readDepth(url,controller.signal);
          if(!controller.signal.aborted)setChecked(prior=>({...prior,[url]:!depth.mm.some(Boolean)}));
        }catch{ /* Without depth, keep the reported tracking status. */ }
      }
    })();
    return ()=>controller.abort();
  },[blindDepths]);
  const decisions=trace.decisions.map(d=>checked[d.depth]?{...d,status:'blackout' as const,visible:false}:d);
  const current=decisionAt(decisions,time);
  const decision:Decision|undefined=current>=0?decisions[current]:undefined;
  const depthUrl=open&&channel==='depth'?decision?.depth:undefined;
  useEffect(()=>{
    if(!depthUrl)return;
    const controller=new AbortController();
    readDepth(depthUrl,controller.signal).then(value=>{
      if(!controller.signal.aborted)setDepthFrame({url:depthUrl,value});
    },()=>{
      if(!controller.signal.aborted)setDepthFrame({url:depthUrl});
    });
    return ()=>controller.abort();
  },[depthUrl]);
  const status=decision?.status??'unknown';
  const buckets=statusBuckets(decisions);
  const at=decisionAt(decisions,time);
  return <section className="discover-camera" aria-label="Robot camera">
    <div className="discover-camera-head">
      <h2>Robot camera</h2>
      <span className="discover-visibility" data-visibility={status} style={{'--tone':tone[status]} as CSSProperties}>
        <i aria-hidden="true"/>{decision?visibilityLabel(status):'Before the first sampled frame'}</span>
      <output>{decision?`${decision.time.toFixed(2)} s · sample ${current+1} of ${decisions.length}`:''}</output>
      {trace.camera&&<span className="discover-camera-spec">{trace.camera.width} × {trace.camera.height}
        {trace.camera.rateHz&&` · ${trace.camera.rateHz} Hz`}{trace.camera.mount&&` · ${trace.camera.mount}`}</span>}
      <span className="seg discover-camera-channels" role="group" aria-label="Camera channel">
        {(['image','depth'] as const).map(name=><button key={name} type="button" aria-pressed={channel===name}
          onClick={()=>setChannel(name)}>{name==='image'?'RGB':'Depth'}</button>)}
      </span>
      <button type="button" className="plain" aria-expanded={open} onClick={()=>setOpen(!open)}>{open?'Hide feed':'Show feed'}</button>
    </div>
    {open&&<>
      <div className="discover-camera-body">
        <figure className="discover-feed" data-visibility={decision?status:'none'} data-decision-time={decision?.time}>
          {decision
            ? channel==='depth' ? <DepthFeed key={decision.depth} url={decision.depth} time={decision.time}
                depth={depthFrame?.url===decision.depth?depthFrame.value:undefined}
                failed={depthFrame?.url===decision.depth&&!depthFrame.value}/>
              : <img src={decision.image} data-channel="image" alt={`Robot camera at ${decision.time.toFixed(2)} s`}
                aria-label="Robot camera decision" data-decision-time={decision.time} decoding="async"/>
            : <p className="discover-feed-empty">The feed starts with the first frame the policy saw.</p>}
          {decision?.status==='blackout'&&<span className="discover-feed-note">Camera blackout: no valid depth in this sample.</span>}
          <figcaption>
            {decision?.phase&&<span className="discover-action">{phases[decision.phase]??decision.phase}</span>}
            {(decision?.reason??(decision?.status==='occluded'?'Nothing is being tracked in this frame.':undefined))&&
              <span>{decision?.reason??'Nothing is being tracked in this frame.'}</span>}
          </figcaption>
          {decision?.estimates&&<ul className="discover-estimates" aria-label="What the camera estimates">
            {decision.estimates.map((estimate,i)=><li key={estimate.label+i} data-state={estimate.state}
              style={{'--tone':estimateTone[estimate.state]} as CSSProperties}>{estimate.label} · {estimate.state}
              {estimate.visiblePx>0&&` · ${Math.round(estimate.visiblePx)} px`}
              {estimate.confidence!==undefined&&` · ${Math.round(estimate.confidence*100)}%`}</li>)}
          </ul>}
        </figure>
        <dl className="facts discover-evidence discover-camera-evidence">{cameraRows({...trace,decisions}).map(([label,value])=>
          <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
          {trace.perception?.blindReason&&<div><dt>Blind because</dt><dd>{trace.perception.blindReason}</dd></div>}
        </dl>
      </div>
      <div className="discover-strip" role="group" aria-label="Sampled camera frames">
        {buckets.map((bucket,i)=><button key={i} type="button" data-status={bucket.status} data-sample-time={bucket.start}
          aria-label={`${visibilityLabel(bucket.status)} at ${bucket.start.toFixed(2)} s`} aria-current={i===at||undefined}
          style={{'--tone':tone[bucket.status]} as CSSProperties} onClick={()=>onScrub(bucket.start)}/>)}
        <span className="discover-strip-key">{(['visible','occluded','lost','blackout'] as Visibility[]).map(state=>
          <span key={state} data-status={state} style={{'--tone':tone[state]} as CSSProperties}>{visibilityLabel(state)}</span>)}</span>
      </div>
    </>}
  </section>;
}
