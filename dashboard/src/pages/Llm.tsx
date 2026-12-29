import { useEffect, useState } from 'preact/hooks';
import { api } from '../api';
import { AsyncView, Busy, MetricList, Page, ResultView } from '../components';
import { useAction, useRemote } from '../hooks';

const SIZES = [10, 30, 50];

export function Llm() {
  const status = useRemote((_refresh, signal) => api.llmStatus(signal), []);
  const build = useAction(api.buildLlm);
  const reliability = useAction(api.llmReliability);
  const [n, setN] = useState(10);

  useEffect(() => { if (build.data) status.reload(); }, [build.data]);

  return (
    <Page title="Local LLM" intro="A small language model (flan-t5-small, stored next to the server) only rephrases answers that are already recorded. It never decides what the patient has.">
      <section aria-labelledby="llm-status-heading">
        <h2 id="llm-status-heading">Model status</h2>
        <AsyncView remote={status}>
          {(s) => (
            <>
              <MetricList metrics={[
                { label: 'Model', value: s.name },
                { label: 'Saved on disk', value: s.built ? 'Yes' : 'No' },
                { label: 'Loaded in memory', value: s.loaded ? 'Yes' : 'Not yet' },
              ]} />
              {!s.built && (
                <>
                  <p>The model has not been downloaded. Downloading it needs internet access and a few hundred megabytes of disk space.</p>
                  <button type="button" disabled={build.loading} onClick={() => build.run()}>Download and save the model</button>
                  <Busy loading={build.loading} error={build.error} label="Downloading the model." />
                </>
              )}
            </>
          )}
        </AsyncView>
      </section>

      <section aria-labelledby="reliability-heading">
        <h2 id="reliability-heading">Is it reliable enough?</h2>
        <form class="inline-form" onSubmit={(e) => { e.preventDefault(); reliability.run(n, false); }}>
          <label>Patients to test
            <select value={n} onChange={(e) => setN(Number((e.target as HTMLSelectElement).value))}>
              {SIZES.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </label>
          <button type="submit" disabled={reliability.loading || status.data?.built === false}>Run the reliability check</button>
        </form>
        <Busy loading={reliability.loading} error={reliability.error} label="Checking the model. This can take up to a minute." />
        {reliability.data && <ResultView result={reliability.data} />}
      </section>
    </Page>
  );
}
