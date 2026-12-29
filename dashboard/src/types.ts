export interface Metric { label: string; value: string }
export interface Table { name: string; caption: string; columns: string[]; numericColumns: boolean[]; rows: (string | null)[][] }
export interface Chart { name: string; title: string; alt: string; pngBase64: string }
export interface AnalysisResult {
  id: string; title: string; disclaimer: string; elapsedSeconds: number | null;
  metrics: Metric[]; tables: Table[]; charts: Chart[]; notes: string[];
}
export interface TestResults { q1: AnalysisResult; q2: AnalysisResult; q3: AnalysisResult; q4: AnalysisResult }
export interface LlmStatus { name: string; folder: string; built: boolean; loaded: boolean }
export interface ServerStatus {
  dataDir: string; dataLoaded: boolean; computed: string[]; downloadsAllowed: boolean; disclaimer: string;
  files: { name: string; present: boolean }[]; llm: LlmStatus;
}
export interface PatientListing { position: number; age: number; sex: string; reasonForConsulting: string }
export interface PatientPage { total: number; offset: number; patients: PatientListing[] }
export type Policy = 'INFO_GAIN' | 'FREQUENCY' | 'RANDOM';
export interface InterviewInput { patientPosition: number; maxQuestions: number; useLlm: boolean; policy: Policy; stopAt: number }
export interface Interview {
  patient: PatientListing; policy: string; stoppedAtConfidence: boolean;
  turns: { turn: number; question: string; recorded: boolean; reply: string; replySource: string; topPathology: string; topProbability: number }[];
  differential: { pathology: string; probability: number }[];
  evaluationOnly: { truePathology: string };
}
export interface PatientAnswer {
  matched: string | null; similarity: number | null; recorded: boolean; reply: string; replySource: string;
  otherCandidates: string[]; disclaimer: string;
}
export interface Summary {
  title: string; disclaimer: string; agentLine: string; recommendations: string[];
  answers: { id: string; question: string; answer: string; meaning: string }[];
}
