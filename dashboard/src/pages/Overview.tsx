import { api } from '../api';
import { AsyncView, MetricList, Page, DataTable } from '../components';
import { useRemote } from '../hooks';
import { navItems } from '../nav';

export function Overview() {
  const remote = useRemote((_refresh, signal) => api.status(signal), []);
  return (
    <Page title="Overview" intro="Results for the DDXPlus synthetic patient data: statistical tests, prediction models, a question-asking agent and a small local language model.">
      <AsyncView remote={remote}>
        {(s) => (
          <>
            <section aria-labelledby="status-heading">
              <h2 id="status-heading">Server and data</h2>
              <MetricList metrics={[
                { label: 'Data loaded', value: s.dataLoaded ? 'Yes' : 'Not yet' },
                { label: 'Local LLM', value: `${s.llm.name}: ${s.llm.built ? 'built' : 'not built'}` },
                { label: 'Results ready', value: s.computed.length ? String(s.computed.length) : 'None yet' },
              ]} />
              <DataTable table={{
                name: 'files', caption: 'Data files', columns: ['File', 'Present'], numericColumns: [false, false],
                rows: s.files.map((f) => [f.name, f.present ? 'Yes' : 'No']),
              }} />
            </section>
            <section aria-labelledby="where-heading">
              <h2 id="where-heading">Where to look</h2>
              <ul class="cards">
                {navItems.slice(1).map((item) => (
                  <li key={item.path}>
                    <a href={`#/${item.path}`}>{item.label}</a>
                    <p>{item.description}</p>
                  </li>
                ))}
              </ul>
            </section>
            <p class="muted">{s.disclaimer}</p>
          </>
        )}
      </AsyncView>
    </Page>
  );
}
