import { useEffect, useState } from 'react';

/** One step of a longer request, as the robot reads it. */
export type StepState='pending'|'running'|'verified'|'failed';
export type Step={text:string;state:StepState;tries:number;how?:'pushed'};
export type StepStop={code:string;reason:string;step:number|null};
export type Plan={task:string;steps:Step[];message:string|null;question:boolean};

/** Requests with more than one step, or with a place that is named by another object. Pushing blocks on the board is not one. */
export function isStepsTask(text:string){
  if(/\d/.test(text)||/\bpush\b.*\binto\b/i.test(text)||/^\s*(?:separate|line\s+up|open)\b/i.test(text)||/\bblocks?\b|\b(?:left|right)\s+of\s+.*\bby\b/i.test(text))return false;
  return /^\s*(?:please\s+)?(?:push|slide)\b.*\b(?:left|right|forwards?|back|backwards?)\s*[.!]?\s*$/i.test(text)
    ||/[;,.]\s*(?:and\s+)?(?:then|next|after\s+that|finally)\b|\b(?:and\s+then|then|afterwards|after\s+that)\b/i.test(text)
    ||/^\s*(?:please\s+)?(?:put|place|set|move|stack|pick\s+up|lift|take)\b.*\s(?:on|onto|on\s+top\s+of|beside|next\s+to|in\s+front\s+of|behind|left\s+of|right\s+of)\s+(?:the|a|an|it)\b/i.test(text)
      &&!/\bon\s+(?:the\s+)?(?:counter|table|board|bench)\b/i.test(text);
}

/** What to say beside a step, so that colour or a mark is never the only sign. */
export function stepStatus(step:Step,ended:boolean){
  const again=step.tries>1?` · try ${step.tries}`:'';
  const pushed=step.how==='pushed'?' · by pushing, because no lift was possible':'';
  return (step.state==='verified'?`Done and checked by the camera${step.tries>1?` · took ${step.tries} tries`:step.tries===0?' · it was already so':''}`
    :step.state==='failed'?'Stopped here'+again
    :step.state==='running'?(ended?'Not confirmed':'Doing this now')+again
    :ended?'Not started':'Waiting')+pushed;
}

/** The step that a run ended on, and why. Null while it runs or when every step held. */
export function stopText(steps:Step[],stop:StepStop|null|undefined){
  if(!stop)return null;
  return stop.step===null?stop.reason:`Step ${stop.step} of ${steps.length}: ${stop.reason}`;
}

/** The plan for the text in the box, a moment after typing ends. Nothing moves to make it. */
export function usePlan(task:string,wanted:boolean,read:(task:string,signal:AbortSignal)=>Promise<Omit<Plan,'task'>>){
  const [plan,setPlan]=useState<Plan|null>(null),[error,setError]=useState('');
  useEffect(()=>{
    setError('');
    if(!wanted)return;
    const abort=new AbortController();
    const timer=window.setTimeout(()=>{
      read(task,abort.signal).then(found=>{if(!abort.signal.aborted)setPlan({task,...found});})
        .catch(e=>{if(!abort.signal.aborted)setError(e instanceof Error?e.message:'Could not read the steps.');});
    },300);
    return ()=>{clearTimeout(timer);abort.abort();};
    // `read` is the same request every time.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  },[task,wanted]);
  return {plan:wanted&&plan?.task===task?plan:null,error:wanted?error:''};
}
