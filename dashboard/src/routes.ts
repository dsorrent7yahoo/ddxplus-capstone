import type { ComponentType } from 'preact';
import { Audit, Models, Tests } from './pages/Analyses';
import { AgentEvaluation } from './pages/AgentEvaluation';
import { InterviewSimulator } from './pages/Interview';
import { Llm } from './pages/Llm';
import { Overview } from './pages/Overview';
import { SummaryPage } from './pages/Summary';

export const routes: Record<string, ComponentType> = {
  overview: Overview,
  audit: Audit,
  tests: Tests,
  models: Models,
  agent: AgentEvaluation,
  interview: InterviewSimulator,
  llm: Llm,
  summary: SummaryPage,
};
