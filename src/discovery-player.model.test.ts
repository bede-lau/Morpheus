import assert from 'node:assert/strict';
import test from 'node:test';
import { initialDiscoveryPlayer, updateDiscoveryPlayer } from './discovery-player';

// Every order of events up to a depth, not a sample: the approach of a TLA+ model checker, on the real reducer.
type State=typeof initialDiscoveryPlayer;
const end=2;
type Action=Parameters<typeof updateDiscoveryPlayer>[1];
const actions=(s:State):Action[]=>[{type:'reset'},{type:'pause'},{type:'replay'},{type:'resume',end},{type:'camera',view:'close-up'},{type:'camera',view:'overview'},
  ...[0,1,end].map(time=>({type:'scrub' as const,time})),
  // Ticks from the current clock and from one that was already cancelled.
  ...[0,1,5].flatMap(elapsed=>[s.playback.epoch,s.playback.epoch-1].map(epoch=>({type:'tick' as const,epoch,elapsed,end})))];
// Epochs only grow, so states that differ only there behave the same.
const key=({playback:{epoch:_,...p},camera}:State)=>JSON.stringify([p,camera]);

test('replay rules hold in every reachable state',()=>{
  const seen=new Map([[key(initialDiscoveryPlayer),initialDiscoveryPlayer]]),queue=[initialDiscoveryPlayer];
  let steps=0;
  while(queue.length){
    const s=queue.shift()!;
    for(const action of actions(s)){
      const n=updateDiscoveryPlayer(s,action),p=n.playback,at=JSON.stringify([s,action,n]);
      steps++;
      assert.ok(p.time>=0&&p.time<=end,'time stays inside the replay '+at);
      assert.ok(!p.playing||p.started&&p.time<=end,'playing means started '+at);
      assert.ok(p.epoch>=s.playback.epoch,'clocks never go back '+at);
      if(action.type==='tick'&&action.epoch!==s.playback.epoch)assert.deepEqual(n,s,'a cancelled clock changes nothing '+at);
      if(['pause','scrub','reset'].includes(action.type))assert.equal(p.playing,false,at);
      if(action.type==='camera')assert.deepEqual(p,s.playback,'the camera never moves the replay '+at);
      if(p.playing){
        const last=updateDiscoveryPlayer(n,{type:'tick',epoch:p.epoch,elapsed:end+1,end}).playback;
        assert.ok(!last.playing&&last.time===end,'a playing replay can always finish '+at);
      }
      if(!seen.has(key(n))){seen.set(key(n),n);queue.push(n);}
    }
  }
  assert.ok(seen.size>10&&steps>100,`explored ${seen.size} states, ${steps} steps`);
});
