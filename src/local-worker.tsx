import { ArrowUpRight } from 'lucide-react';
import { lazy, Suspense } from 'react';
import { choreHref, hostedChoreLocation, LOCAL_CHORE, LOCAL_VIEW_INFO, supportsHostedChore, type LocalView } from './hosted';
import { useWorker } from './use-worker';
import { Shell } from './ui/shell';
import './local-worker.css';

/** Honest stand-in for local-worker views on hosted deployments. */
const Discovery = lazy(() => import('./discovery-view'));

export function HostedDiscovery({ ownerKey }: { ownerKey?: string }) {
  if (!supportsHostedChore(location.search)) return <WorkerHandoff kind="discover" unsupported/>;
  // An archived recording is readable even while the simulator is unavailable.
  if (hostedChoreLocation(location.search).run) {
    return <Suspense fallback={<p role="status">Opening saved Chore…</p>}><Discovery hostedChore ownerKey={ownerKey}/></Suspense>;
  }
  return <ChoreSetup ownerKey={ownerKey}/>;
}

function ChoreSetup({ ownerKey }: { ownerKey?: string }) {
  const { state, retry } = useWorker('discovery');
  const waiting = <Shell section="teach" page="discover" title="Discover skills" className="worker-page">
    <section className="worker-card"><h1>G1 tabletop chore</h1>
      <p role="status">{state === 'checking' ? 'Checking the G1 simulator…' : 'Opening Chore…'}</p>
    </section>
  </Shell>;
  if (state === 'checking') return waiting;
  if (state !== 'ready') return <WorkerHandoff kind="discover" retry={retry} offline={state === 'offline'}/>;
  return <Suspense fallback={waiting}><Discovery hostedChore ownerKey={ownerKey}/></Suspense>;
}

export function WorkerHandoff({ kind, retry, offline, unsupported }: {
  kind: LocalView; retry?: () => void; offline?: boolean; unsupported?: boolean;
}) {
  const view = LOCAL_VIEW_INFO[kind];
  return <Shell section="teach" page={kind} title={view.title} className="worker-page">
    <section className="worker-card">
      <span className="badge" data-tone="warn">{unsupported ? 'Chore only' : 'Runs on your computer'}</span>
      <h1>{view.title}</h1>
      {unsupported ? <p>This link does not match a supported G1 Chore run. Open the blue mug and sponge task here, or use the local setup for other rooms and tasks.</p> : <>
        {retry && <p role="status">{offline ? 'Could not reach the hosted simulator. Check your connection and try again.' : 'The hosted G1 simulator is unavailable.'}</p>}
        <p>{view.blurb}</p>
      </>}
      {kind === 'discover' ?
        <p className="worker-note">Follow the setup guide to start the simulator and web app on your computer. Once the app is running on port 5197, open Chore, review both steps and select Discover.</p> :
        <p className="worker-note">To run this workflow, clone the repository, install the Python training environment and start the worker described in the setup guide, then open this page on <code>127.0.0.1</code>.</p>}
      <div className="worker-actions">
        {kind === 'discover' ? <>
          {retry && <button className="primary" onClick={retry}>Check again</button>}
          {unsupported && <a className="btn primary" href={choreHref}>Open Chore</a>}
          <a className="btn" href={LOCAL_CHORE.guide} target="_blank" rel="noreferrer">Chore setup guide <ArrowUpRight size={15} aria-hidden="true"/></a>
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
