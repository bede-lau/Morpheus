import { ArrowUpRight } from 'lucide-react';
import { LOCAL_CHORE, LOCAL_VIEW_INFO, type LocalView } from './hosted';
import { Shell } from './ui/shell';
import './local-worker.css';

/** Honest stand-in for local-worker views on hosted deployments. */
export function WorkerHandoff({ kind }: { kind: LocalView }) {
  const view = LOCAL_VIEW_INFO[kind];
  return <Shell section="teach" page={kind} title={view.title} className="worker-page">
    <section className="worker-card">
      <span className="badge" data-tone="warn">Runs on your computer</span>
      <h1>{view.title}</h1>
      <p>{view.blurb}</p>
      {kind === 'discover' ?
        <p className="worker-note">Follow the setup guide to start the simulator and web app on your computer. Once the app is running on port 5197, open Chore, review both steps and select Discover.</p> :
        <p className="worker-note">To run this workflow, clone the repository, install the Python training environment and start the worker described in the setup guide, then open this page on <code>127.0.0.1</code>.</p>}
      <div className="worker-actions">
        {kind === 'discover' ? <>
          <a className="btn primary" href={LOCAL_CHORE.guide} target="_blank" rel="noreferrer">Chore setup guide <ArrowUpRight size={15} aria-hidden="true"/></a>
          <a className="btn" href={LOCAL_CHORE.url} target="_blank" rel="noreferrer">Open Chore locally <ArrowUpRight size={15} aria-hidden="true"/></a>
          <a className="btn" href={view.guide} target="_blank" rel="noreferrer">Kitchen lift guide</a>
        </> : <a className="btn primary" href={view.guide} target="_blank" rel="noreferrer">Local setup guide <ArrowUpRight size={15} aria-hidden="true"/></a>}
        <a className="btn" href="/?view=train&robot=so101">Train SO-101 in this tab</a>
        <a className="btn" href="/?view=workspace">Compare robots</a>
        <a className="btn" href="/?view=robots">Robot library</a>
      </div>
      <p className="hint">The tour, the robot comparison and the robot library work here without any setup.</p>
    </section>
  </Shell>;
}
