import { useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Analysis, Queue } from './Analysis';
import { Summary, useLoad } from './client';
import { Dashboard } from './Dashboard';
import { Icon } from './Icon';
import { Network } from './Network';
import { DriftMonitor, ModelLab, System } from './Research';
import { WalletAnalysis } from './WalletAnalysis';
import { Workflows } from './Workflows';
import './style.css';

const navigation = [
  { label: 'Workspace', pages: [
    ['Overview', 'overview'], ['Network explorer', 'network'], ['Transaction analysis', 'transaction'],
    ['Entity analysis', 'entity'], ['Investigation queue', 'queue'], ['Data and batches', 'data'],
  ] },
  { label: 'Research', pages: [
    ['Model lab', 'lab'], ['Drift monitoring', 'trend'], ['Explanations', 'evidence'], ['System status', 'system'],
  ] },
] as const;
type Page = typeof navigation[number]['pages'][number][0];

function App() {
  const [page, setPage] = useState<Page>('Overview');
  const [id, setId] = useState('');
  const [search, setSearch] = useState('');
  const [requestedId, setRequestedId] = useState<string>();
  const [revision, setRevision] = useState(0);
  const [overviewRevision, setOverviewRevision] = useState(0);
  const { data: overview, error } = useLoad<Summary>('/overview', overviewRevision);
  const { data: health } = useLoad<{ status: string; model_loaded: boolean }>('/health');

  function navigate(target: Page) {
    setRequestedId(undefined);
    if (target === 'Overview' && page !== 'Overview') setOverviewRevision((previous) => previous + 1);
    setPage(target);
  }

  function inspect(value: string) {
    setId(value);
    setRequestedId(value);
    setRevision((previous) => previous + 1);
    setPage('Transaction analysis');
  }

  const content = {
    'Overview': <Dashboard summary={overview} summaryError={error} openQueue={() => navigate('Investigation queue')}
      openLab={() => navigate('Model lab')} inspect={inspect} />,
    'Network explorer': <Network id={id} select={setId} />,
    'Transaction analysis': <Analysis id={id} select={setId} initialId={requestedId} />,
    'Entity analysis': <WalletAnalysis />,
    'Investigation queue': <Queue id={id} select={setId} />,
    'Data and batches': <Workflows investigate={inspect} />,
    'Model lab': <ModelLab />,
    'Drift monitoring': <DriftMonitor />,
    'Explanations': <Analysis id={id} select={setId} explainOnly />,
    'System status': <System />,
  };

  return <div className="shell">
    <aside className="sidebar">
      <button className="brand" aria-label="ARGUS home" onClick={() => navigate('Overview')}>
        <span className="brand-mark" aria-hidden="true"><span /></span>
        <span><strong>ARGUS</strong><small>Financial Intelligence</small></span>
      </button>
      <nav aria-label="Investigation console">
        {navigation.map((group) => <div className="nav-group" key={group.label}>
          <div className="nav-label">{group.label}</div>
          {group.pages.map(([name, icon]) => <button key={name} aria-label={name} title={name}
            aria-current={page === name ? 'page' : undefined}
            onClick={() => navigate(name)}>
            <Icon name={icon} size={16} /><span>{name}</span>
            {page === name && <Icon name="chevron" size={13} />}
          </button>)}
        </div>)}
      </nav>
      <div className="sidebar-note">
        <span className="sidebar-note-icon"><Icon name="shield" size={17} /></span>
        <div><strong>Research workspace</strong><small>Human review required</small></div>
      </div>
    </aside>
    <main className="workspace">
      <div className="topbar">
        <div className="breadcrumb"><span>Console</span><Icon name="chevron" size={13} /><strong>{page}</strong></div>
        <form className="top-search" onSubmit={(event) => { event.preventDefault(); inspect(search.trim()); }}>
          <Icon name="search" size={16} />
          <label className="sr-only" htmlFor="global-search">Search transaction ID</label>
          <input id="global-search" value={search} onChange={(event) => setSearch(event.target.value)}
            placeholder="Search transaction ID…" pattern="[0-9]{1,19}" inputMode="numeric" required />
          <button type="submit" aria-label="Open transaction"><Icon name="arrow" size={15} /></button>
        </form>
        <div className="top-status">
          {overview?.fixture && <span className="fixture">Synthetic fixture</span>}
          <span className={health ? 'status-pill online' : 'status-pill'}><i />{health ? 'API online' : 'API unavailable'}</span>
        </div>
      </div>
      <div className="workspace-body">
        {page !== 'Overview' && <div className="page-heading"><h1>{page}</h1></div>}
        <div className="content" key={page + ':' + revision}>{content[page]}</div>
        <footer>Model scores support human review. A score cannot establish criminal activity.</footer>
      </div>
    </main>
  </div>;
}

const mount = document.getElementById('root');
if (mount) createRoot(mount).render(<App />);
