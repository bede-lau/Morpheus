import { ArrowUpRight } from 'lucide-react';
import { Brand } from './brand';
import { LOCAL_VIEW_INFO, type LocalView } from './hosted';
import './local-worker.css';

/** Honest stand-in for local-worker views on hosted deployments. */
export function WorkerHandoff({ kind }: { kind: LocalView }) {
  const view = LOCAL_VIEW_INFO[kind];
  return <main className="worker-page">
    <header><a href="/" aria-label="Morpheus home"><Brand/></a><a href="/?view=robots">Robot library</a></header>
    <section className="worker-card">
      <h1>{view.title}</h1>
      <p>{view.blurb}</p>
      <p className="worker-note">Run it locally: clone the repo, install the Python training environment and start the worker described in the setup guide, then open this page on <code>127.0.0.1</code>.</p>
      <div className="worker-actions">
        <a className="worker-primary" href={view.guide} target="_blank" rel="noreferrer">Local setup guide <ArrowUpRight size={15}/></a>
        <a href="/">Back to the demo</a>
        <a href="/?view=robots">Robot library</a>
        <a href="/?view=workspace">Open workspace</a>
      </div>
      <p className="worker-fine">The hosted kitchen demo, workspace and robot library work without any setup.</p>
    </section>
  </main>;
}
