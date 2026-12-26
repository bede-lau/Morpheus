import { useEffect, type ReactNode } from 'react';
import { ArrowRight, GraduationCap, House, ScanLine, Scale, createLucideIcon, type LucideIcon } from 'lucide-react';
import { Brand } from '../brand';
import './theme.css';

/** A jointed robot arm with an open gripper, drawn on the same grid and stroke as the other icons. */
const RobotArm = createLucideIcon('robot-arm', [
  ['path', { d: 'M2 22h11', key: 'base' }], ['path', { d: 'M7.5 22v-4.5', key: 'post' }], ['circle', { cx: '7.5', cy: '15', r: '2.5', key: 'elbow' }],
  ['path', { d: 'm8.8 12.8 3.8-6', key: 'arm' }], ['circle', { cx: '13.8', cy: '4.6', r: '2.6', key: 'wrist' }],
  ['path', { d: 'm16 6 2.4 2.2', key: 'hand' }], ['path', { d: 'M16.4 12.4a3.2 3.2 0 1 1 5.4-3', key: 'grip' }]]);
export type Section = 'home' | 'space' | 'robot' | 'teach' | 'compare';
type Page = { id: string; label: string; href: string };
/** The journey, in order. The bar shows the four steps; each step lists its pages in the second row. */
export const sections: { id: Exclude<Section, 'home'>; label: string; icon: LucideIcon; pages: Page[] }[] = [
  { id: 'space', label: 'Space', icon: ScanLine, pages: [
    { id: 'scan', label: 'Import a scan', href: '/?view=train&room=custom' },
    { id: 'builder', label: 'Room builder', href: '/?view=builder' },
    { id: 'objects', label: 'Swap in objects', href: '/?view=objects' },
    { id: 'demo', label: 'Take the tour', href: '/?view=demo' }] },
  { id: 'robot', label: 'Robot', icon: RobotArm, pages: [
    { id: 'robots', label: 'Robot library', href: '/?view=robots' }] },
  { id: 'teach', label: 'Teach', icon: GraduationCap, pages: [
    { id: 'discover', label: 'Discover skills', href: '/?view=discover' },
    { id: 'train', label: 'Walk a route', href: '/?view=train&room=kitchen' },
    { id: 'so101', label: 'Tabletop arm', href: '/?view=train&robot=so101' },
    { id: 'vision', label: 'Follow an object', href: '/?view=vision' },
    { id: 'crossing', label: 'Avoid obstacles', href: '/?view=crossing&crowd=right' }] },
  { id: 'compare', label: 'Compare', icon: Scale, pages: [
    { id: 'workspace', label: 'Compare robots', href: '/?view=workspace' }] },
];

export function Shell({ section, page, title, next, className, children }: {
  section: Section; page?: string; title: string; next?: { label: string; href: string }; className?: string; children: ReactNode;
}) {
  useEffect(() => { document.title = title + ' · Morpheus'; }, [title]);
  // On a phone the page row scrolls sideways: bring the current page into view.
  useEffect(() => { document.querySelector('.bar-sub [aria-current=page]')?.scrollIntoView({ inline: 'center', block: 'nearest' }); }, [page]);
  const here = sections.find(s => s.id === section);
  return <div className={'app' + (className ? ' ' + className : '')}>
    <a className="skip" href="#content">Skip to content</a>
    <header className="bar">
      <div className="bar-main">
        <a href="/" aria-label="Morpheus home"><Brand/></a>
        <nav aria-label="Main" style={{ display: 'contents' }}><ol className="route">{sections.map(s => <li key={s.id}>
          <a href={s.pages[0].href} aria-current={s.id === section ? 'true' : undefined}>{s.label}</a></li>)}</ol></nav>
      </div>
      {here && <div className="bar-sub">
        <nav aria-label={here.label + ' pages'} style={{ minWidth: 0 }}><ul>{here.pages.map(p => <li key={p.id}>
          <a href={p.href} aria-current={p.id === page ? 'page' : undefined}>{p.label}</a></li>)}</ul></nav>
        {next && <a className="next" href={next.href} aria-label={'Next: ' + next.label}><span>Next: {next.label}</span><ArrowRight size={16} aria-hidden="true"/></a>}
      </div>}
    </header>
    <main id="content" tabIndex={-1} style={{ outline: 0 }}>{children}</main>
    <nav className="tabs" aria-label="Main, compact">
      <a href="/" aria-current={section === 'home' ? 'page' : undefined}><House size={20} aria-hidden="true"/>Home</a>
      {sections.map(({ id, label, icon: Icon, pages }) => <a key={id} href={pages[0].href} aria-current={id === section ? 'true' : undefined}><Icon size={20} aria-hidden="true"/>{label}</a>)}
    </nav>
  </div>;
}
