import type {
  AnalysisResult, Interview, InterviewInput, LlmStatus, PatientAnswer, PatientPage, ServerStatus, Summary, TestResults,
} from './types';

const RESULT = 'id title disclaimer elapsedSeconds metrics { label value } tables { name caption columns numericColumns rows } '
  + 'charts { name title alt pngBase64 } notes';

async function request<T>(query: string, variables: Record<string, unknown> = {}, signal?: AbortSignal): Promise<T> {
  const response = await fetch('/graphql', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query, variables }), signal,
  });
  if (!response.ok) throw new Error(`The server answered with status ${response.status}.`);
  const body = (await response.json()) as { data?: T; errors?: { message: string }[] };
  if (body.errors?.length) throw new Error(body.errors.map((e) => e.message).join(' '));
  return body.data as T;
}

export const api = {
  status: (signal?: AbortSignal) => request<{ status: ServerStatus }>(
    '{ status { dataDir dataLoaded computed downloadsAllowed disclaimer files { name present } llm { name folder built loaded } } }',
    {}, signal).then((d) => d.status),

  audit: (refresh: boolean, signal?: AbortSignal) => request<{ audit: AnalysisResult }>(
    `query($r: Boolean!) { audit(refresh: $r) { ${RESULT} } }`, { r: refresh }, signal).then((d) => d.audit),

  tests: (refresh: boolean, signal?: AbortSignal) => request<{ tests: TestResults }>(
    `query($r: Boolean!) { tests(refresh: $r) { q1 { ${RESULT} } q2 { ${RESULT} } q3 { ${RESULT} } q4 { ${RESULT} } } }`,
    { r: refresh }, signal).then((d) => d.tests),

  models: (refresh: boolean, signal?: AbortSignal) => request<{ models: AnalysisResult }>(
    `query($r: Boolean!) { models(refresh: $r) { ${RESULT} } }`, { r: refresh }, signal).then((d) => d.models),

  agentEvaluation: (n: number, refresh: boolean, signal?: AbortSignal) => request<{ agentEvaluation: AnalysisResult }>(
    `query($n: Int!, $r: Boolean!) { agentEvaluation(n: $n, refresh: $r) { ${RESULT} } }`, { n, r: refresh }, signal)
    .then((d) => d.agentEvaluation),

  agentPatients: (offset: number, limit: number, signal?: AbortSignal) => request<{ agentPatients: PatientPage }>(
    'query($o: Int!, $l: Int!) { agentPatients(offset: $o, limit: $l) { total offset patients { position age sex reasonForConsulting } } }',
    { o: offset, l: limit }, signal).then((d) => d.agentPatients),

  interview: (input: InterviewInput, signal?: AbortSignal) => request<{ interview: Interview }>(
    `query($i: InterviewInput!) { interview(input: $i) { patient { position age sex reasonForConsulting } policy stoppedAtConfidence
      turns { turn question recorded reply replySource topPathology topProbability }
      differential { pathology probability } evaluationOnly { truePathology } } }`, { i: input }, signal).then((d) => d.interview),

  askPatient: (text: string, patientPosition: number, useLlm: boolean, signal?: AbortSignal) => request<{ askPatient: PatientAnswer }>(
    'query($i: AskInput!) { askPatient(input: $i) { matched similarity recorded reply replySource otherCandidates disclaimer } }',
    { i: { text, patientPosition, useLlm } }, signal).then((d) => d.askPatient),

  llmStatus: (signal?: AbortSignal) => request<{ llmStatus: LlmStatus }>(
    '{ llmStatus { name folder built loaded } }', {}, signal).then((d) => d.llmStatus),

  buildLlm: (signal?: AbortSignal) => request<{ buildLlm: LlmStatus }>(
    'mutation { buildLlm { name folder built loaded } }', {}, signal).then((d) => d.buildLlm),

  llmReliability: (n: number, refresh: boolean, signal?: AbortSignal) => request<{ llmReliability: AnalysisResult }>(
    `query($n: Int!, $r: Boolean!) { llmReliability(nPatients: $n, refresh: $r) { ${RESULT} } }`, { n, r: refresh }, signal)
    .then((d) => d.llmReliability),

  summary: (refresh: boolean, signal?: AbortSignal) => request<{ summary: Summary }>(
    'query($r: Boolean!) { summary(refresh: $r) { title disclaimer agentLine recommendations answers { id question answer meaning } } }',
    { r: refresh }, signal).then((d) => d.summary),

  deck: (signal?: AbortSignal) => request<{ deck: string }>('{ deck }', {}, signal).then((d) => d.deck),
};
