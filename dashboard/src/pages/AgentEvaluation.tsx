import { useState } from 'preact/hooks';
import { api } from '../api';
import { AsyncView, Page, ResultView } from '../components';
import { useRemote } from '../hooks';

const SIZES = [100, 200, 500, 1000, 3000];

export function AgentEvaluation() {
  const [choice, setChoice] = useState(1000);
  const [n, setN] = useState(1000);
  const remote = useRemote((refresh, signal) => api.agentEvaluation(n, refresh, signal), [n]);
  return (
    <Page title="Question agent" intro="The agent picks the next question by expected information gain. It is compared with asking the most common symptoms first and with asking at random.">
      <form class="inline-form" onSubmit={(e) => { e.preventDefault(); setN(choice); }}>
        <label>
          Simulated patients
          <select value={choice} onChange={(e) => setChoice(Number((e.target as HTMLSelectElement).value))}>
            {SIZES.map((s) => <option key={s} value={s}>{s.toLocaleString()}</option>)}
          </select>
        </label>
        <button type="submit" disabled={remote.loading}>Run evaluation</button>
      </form>
      <AsyncView remote={remote}>{(d) => <ResultView result={d} />}</AsyncView>
    </Page>
  );
}
