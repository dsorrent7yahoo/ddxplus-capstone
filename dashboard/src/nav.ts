export interface NavItem { path: string; label: string; description: string }

export const navItems: NavItem[] = [
  { path: 'overview', label: 'Overview', description: 'Server state, data files and what has been computed.' },
  { path: 'audit', label: 'Data audit', description: 'Row counts, integrity checks and which columns are safe to use.' },
  { path: 'tests', label: 'Business questions', description: 'Questions Q1 to Q4 answered with statistical tests.' },
  { path: 'models', label: 'Models', description: 'Q5: what leakage-safe prediction models can and cannot do.' },
  { path: 'agent', label: 'Question agent', description: 'How well the question-asking agent works on simulated patients.' },
  { path: 'interview', label: 'Interview simulator', description: 'Run one simulated interview and ask the patient your own questions.' },
  { path: 'llm', label: 'Local LLM', description: 'Whether the local language model is reliable enough to use.' },
  { path: 'summary', label: 'Summary', description: 'Plain-language answers, recommendations and the slide deck.' },
];
