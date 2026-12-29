import { useState } from 'preact/hooks';
import { api } from '../api';
import { AsyncView, Busy, DataTable, MetricList, Page } from '../components';
import { useAction, useRemote } from '../hooks';
import type { Interview as InterviewResult, Policy } from '../types';

const PAGE_SIZE = 8;
const POLICIES: { value: Policy; label: string }[] = [
  { value: 'INFO_GAIN', label: 'Most informative question first' },
  { value: 'FREQUENCY', label: 'Most common symptom first' },
  { value: 'RANDOM', label: 'Random question' },
];

function InterviewOutcome({ iv }: { iv: InterviewResult }) {
  const p = iv.patient;
  return (
    <section aria-labelledby="outcome-heading">
      <h2 id="outcome-heading">Interview result</h2>
      <MetricList metrics={[
        { label: 'Patient', value: `Position ${p.position}, ${p.age} years, ${p.sex}` },
        { label: 'Reason for consulting', value: p.reasonForConsulting },
        { label: 'Questions asked', value: String(iv.turns.length) },
        { label: 'Stopped at the confidence threshold', value: iv.stoppedAtConfidence ? 'Yes' : 'No' },
      ]} />
      <DataTable table={{
        name: 'turns', caption: 'Questions and replies', numericColumns: [true, false, false, false, false, true],
        columns: ['Turn', 'Question', 'Patient reply', 'Reply source', 'Leading pathology', 'Probability'],
        rows: iv.turns.map((t) => [String(t.turn), t.question, t.reply, t.replySource, t.topPathology, t.topProbability.toFixed(2)]),
      }} limit={30} />
      <DataTable table={{
        name: 'differential', caption: 'Final differential: the most likely pathologies', numericColumns: [false, true],
        columns: ['Pathology', 'Probability'], rows: iv.differential.map((d) => [d.pathology, d.probability.toFixed(2)]),
      }} />
      <p class="muted">Evaluation only, never shown to the agent: the simulated patient&apos;s true pathology is {iv.evaluationOnly.truePathology}.</p>
    </section>
  );
}

export function InterviewSimulator() {
  const [position, setPosition] = useState('0');
  const [policy, setPolicy] = useState<Policy>('INFO_GAIN');
  const [maxQuestions, setMaxQuestions] = useState('8');
  const [stopAt, setStopAt] = useState('0.9');
  const [useLlm, setUseLlm] = useState(false);
  const [question, setQuestion] = useState('Do you have a fever?');
  const [offset, setOffset] = useState(0);

  const patients = useRemote((_refresh, signal) => api.agentPatients(offset, PAGE_SIZE, signal), [offset]);
  const interview = useAction(api.interview);
  const ask = useAction(api.askPatient);

  return (
    <Page title="Interview simulator" intro="Pick a held-out synthetic patient, let the agent interview them, then ask the patient your own questions. Research only; nothing here is clinical advice.">
      <section aria-labelledby="pick-heading">
        <h2 id="pick-heading">Choose a patient</h2>
        <AsyncView remote={patients}>
          {(page) => (
            <>
              <div class="scroll">
                <table>
                  <caption>Held-out patients {page.offset + 1} to {Math.min(page.offset + PAGE_SIZE, page.total)} of {page.total.toLocaleString()}</caption>
                  <thead>
                    <tr><th scope="col">Position</th><th scope="col">Age</th><th scope="col">Sex</th><th scope="col">Reason for consulting</th><th scope="col">Action</th></tr>
                  </thead>
                  <tbody>
                    {page.patients.map((p) => (
                      <tr key={p.position}>
                        <th scope="row" class="num">{p.position}</th>
                        <td class="num">{p.age}</td>
                        <td>{p.sex}</td>
                        <td>{p.reasonForConsulting}</td>
                        <td><button type="button" class="secondary" aria-label={`Use patient ${p.position}`} onClick={() => setPosition(String(p.position))}>Use</button></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div class="toolbar">
                <button type="button" class="secondary" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>Previous patients</button>
                <button type="button" class="secondary" disabled={offset + PAGE_SIZE >= page.total} onClick={() => setOffset(offset + PAGE_SIZE)}>Next patients</button>
              </div>
            </>
          )}
        </AsyncView>
      </section>

      <section aria-labelledby="run-heading">
        <h2 id="run-heading">Run an interview</h2>
        <form class="form-grid" onSubmit={(e) => {
          e.preventDefault();
          interview.run({ patientPosition: Number(position), maxQuestions: Number(maxQuestions), useLlm, policy, stopAt: Number(stopAt) });
        }}>
          <label>Patient position
            <input type="number" min={0} step={1} required value={position} onInput={(e) => setPosition((e.target as HTMLInputElement).value)} />
          </label>
          <label>Question strategy
            <select value={policy} onChange={(e) => setPolicy((e.target as HTMLSelectElement).value as Policy)}>
              {POLICIES.map((p) => <option key={p.value} value={p.value}>{p.label}</option>)}
            </select>
          </label>
          <label>Maximum questions (1 to 30)
            <input type="number" min={1} max={30} step={1} required value={maxQuestions} onInput={(e) => setMaxQuestions((e.target as HTMLInputElement).value)} />
          </label>
          <label>Stop at confidence (0.5 to 1)
            <input type="number" min={0.5} max={1} step={0.05} required value={stopAt} onInput={(e) => setStopAt((e.target as HTMLInputElement).value)} />
          </label>
          <label class="check">
            <input type="checkbox" checked={useLlm} onChange={(e) => setUseLlm((e.target as HTMLInputElement).checked)} />
            Phrase replies with the local LLM (slower; a guard keeps every reply faithful)
          </label>
          <div><button type="submit" disabled={interview.loading}>Run interview</button></div>
        </form>
        <Busy loading={interview.loading} error={interview.error} label="Running the interview." />
        {interview.data && <InterviewOutcome iv={interview.data} />}
      </section>

      <section aria-labelledby="ask-heading">
        <h2 id="ask-heading">Ask the patient</h2>
        <form class="form-grid" onSubmit={(e) => { e.preventDefault(); ask.run(question, Number(position), useLlm); }}>
          <label class="wide">Your question for patient {position}
            <input type="text" minLength={2} maxLength={300} required value={question} onInput={(e) => setQuestion((e.target as HTMLInputElement).value)} />
          </label>
          <div><button type="submit" disabled={ask.loading}>Ask</button></div>
        </form>
        <Busy loading={ask.loading} error={ask.error} label="Asking the patient." />
        {ask.data && (
          <div class="answer" role="region" aria-label="The patient's answer">
            <p><strong>Patient:</strong> {ask.data.reply}</p>
            <p class="muted">
              {ask.data.matched ? `Matched question: ${ask.data.matched} (similarity ${ask.data.similarity}). ` : 'No question matched. '}
              Reply source: {ask.data.replySource}.
            </p>
            {ask.data.otherCandidates.length > 0 && (
              <>
                <p class="muted">Other possible matches:</p>
                <ul>{ask.data.otherCandidates.map((c) => <li key={c}>{c}</li>)}</ul>
              </>
            )}
          </div>
        )}
      </section>
    </Page>
  );
}
