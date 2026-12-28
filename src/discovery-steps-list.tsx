import { Check, X } from 'lucide-react';
import { stepStatus, type Step } from './discovery-steps';

/** The plan, and how far the robot got. `plan` is set before anything has run. */
export function StepsList({steps,ended=false,plan=false}:{steps:Step[];ended?:boolean;plan?:boolean}){
  return <ol className="discover-steps" aria-label={plan?'Plan':'Steps'}>{steps.map((s,i)=>
    <li key={i} data-state={plan?'pending':s.state} aria-current={!plan&&!ended&&s.state==='running'?'step':undefined}>
      <span className="discover-step-mark" aria-hidden="true">{!plan&&s.state==='verified'?<Check size={14}/>:!plan&&s.state==='failed'?<X size={14}/>:i+1}</span>
      <div><strong>{s.text}</strong>{!plan&&<small>{stepStatus(s,ended)}</small>}</div></li>)}</ol>;
}
