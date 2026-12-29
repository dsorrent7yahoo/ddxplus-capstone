import { api } from '../api';
import { AsyncView, Page, ResultView } from '../components';
import { useRemote } from '../hooks';

export function Audit() {
  const remote = useRemote((refresh, signal) => api.audit(refresh, signal), []);
  return (
    <Page title="Data audit" intro="Checks that the two data files line up, and which columns are known before a consultation starts.">
      <AsyncView remote={remote} recompute>{(d) => <ResultView result={d} />}</AsyncView>
    </Page>
  );
}

export function Tests() {
  const remote = useRemote((refresh, signal) => api.tests(refresh, signal), []);
  return (
    <Page title="Business questions" intro="Four questions about interview length and diagnosis probability, each answered with a statistical test and an effect size.">
      <AsyncView remote={remote} recompute>
        {(d) => <>{(['q1', 'q2', 'q3', 'q4'] as const).map((k) => <ResultView key={k} result={d[k]} />)}</>}
      </AsyncView>
    </Page>
  );
}

export function Models() {
  const remote = useRemote((refresh, signal) => api.models(refresh, signal), []);
  return (
    <Page title="Models" intro="Prediction models trained on one stratified split. Models that use columns computed after the interview are shown only to demonstrate leakage.">
      <AsyncView remote={remote} recompute>{(d) => <ResultView result={d} />}</AsyncView>
    </Page>
  );
}
