import { useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { Shell } from './ui/shell';
import { readRecent } from './ui/recent';
import { discoveryUrl } from './discovery-player';
import { CHORE_TASK, choreHref, HOSTED } from './hosted';
import { acceptsTask } from './web-arm/session';
import g1 from './catalog/unitree-g1-g1.webp';
import go2 from './catalog/unitree-go2-go2.webp';
import stretch from './catalog/hello-robot-stretch-3-stretch.webp';
import './home.css';

const ideas = [HOSTED?'Pick up a cube and place it in a bowl':'Pick up the cup', 'Move the sponge to the left', 'Open the cupboard'];
const teach = (task: string) => HOSTED && task.trim() === CHORE_TASK ? choreHref : acceptsTask(task) ? '/?' + new URLSearchParams({view:'train',robot:'so101',task}) : '/?' + new URLSearchParams({ view: 'discover', room: 'kitchen', ...(task.trim() ? { task: task.trim() } : {}) });

export default function Home({ownerKey}: {ownerKey?: string}) {
  const [task, setTask] = useState(''), [recent] = useState(() => readRecent(ownerKey));
  return <Shell section="home" title="Teach a household robot in simulation" className="home">
    <section className="home-hero">
      <div className="home-start">
        <h1>Teach a household robot in a simulated kitchen</h1>
        <p>Say what you want done. Morpheus works out the movement, tests it from starts it has not seen, and shows you whether it held up.</p>
        <form onSubmit={e => { e.preventDefault(); location.assign(teach(task || (HOSTED ? ideas[0] : ""))); }}>
          <label htmlFor="home-task">What should the robot do?</label>
          <div className="home-ask"><input id="home-task" value={task} maxLength={500} placeholder={ideas[0]} onChange={e => setTask(e.currentTarget.value)}/>
            <button className="primary big">Set it up<ArrowRight size={18} aria-hidden="true"/></button></div>
        </form>
        {HOSTED&&<p className="hint"><a href="/?view=train&robot=so101">Train the SO-101 arm in this browser</a>, open the <a href={choreHref}>G1 mug and sponge chore</a> or <a href="/?view=workspace">compare robots</a>.</p>}
        <ul className="chips" aria-label="Task ideas">{ideas.map(text => <li key={text}><a className="btn" href={teach(text)}>{text}</a></li>)}</ul>
      </div>
      <figure className="stage home-picture">
        <img src="/home/g1-counter.webp" width="1400" height="1050" alt="A simulated Unitree G1 robot reaching over a scanned kitchen counter to lift an avocado"/>
        <figcaption><span className="tape">Simulation</span></figcaption>
      </figure>
    </section>

    {recent.length > 0 && <section className="home-recent" aria-labelledby="home-recent">
      <h2 id="home-recent">Pick up where you left off</h2>
      <ul>{recent.slice(0, 3).map(r => <li key={r.id}><a href={discoveryUrl(r.room, r.id)}><strong>{r.task}</strong>
        <span className="badge" data-tone={r.status === 'passed' ? undefined : 'bad'}>{r.passed}/{r.total} unseen starts</span></a></li>)}</ul>
    </section>}

    <section className="home-route" aria-labelledby="home-route">
      <h2 id="home-route">From your room to a checked skill</h2>
      <ol>
        <li><a href="/?view=train&room=custom"><span className="home-shot"><img src="/rooms/rustic-kitchen.jpg" alt="" loading="lazy"/></span><h3>Start with a space</h3></a>
          <p>Use the sample kitchen, or bring a 3D scan of your own room and mark what is solid.</p></li>
        <li><a href="/?view=robots"><span className="home-shot robots"><img src={go2} alt="" loading="lazy"/><img src={g1} alt="" loading="lazy"/><img src={stretch} alt="" loading="lazy"/></span><h3>Meet the robots</h3></a>
          <p>Turn each one around in 3D, see how big it is and which of them can be taught here.</p></li>
        <li><a href="/?view=discover"><span className="home-shot"><img src="/home/camera.webp" alt="" loading="lazy"/></span><h3>Teach a skill</h3></a>
          <p>Lift, move, push, open, walk a route or follow an object. Skills that pass are saved and reused.</p></li>
        <li><a href="/?view=workspace"><span className="home-shot"><img src="/home/compare.webp" alt="" loading="lazy"/></span><h3>Compare what each can do</h3></a>
          <p>Give three robots the same chore in the same room and see who finishes it.</p></li>
      </ol>
    </section>

    <section className="home-more">
      <div><h2>New here?</h2><p>The tour turns the sample kitchen from a raw scan into a working simulation while you watch. It takes about a minute.</p>
        <a className="btn" href="/?view=demo">Take the tour</a></div>
      <div><h2>What the results mean</h2><p>Everything runs in simulation. A skill counts as verified only when a separate check confirms it from new starting positions. Nothing here has been proven on a physical robot.</p></div>
    </section>
  </Shell>;
}
