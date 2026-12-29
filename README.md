# DDXPlus Medical AI Capstone

A research-only notebook project that asks whether start-of-interview information can predict long diagnostic interviews and guide adaptive questioning. It also builds a synthetic-patient and question-agent prototype with a small local LLM.

> **Research use only.** The data are synthetic. Nothing here is a diagnosis, medication guidance or advice for patient care.

**Repository:** https://github.com/dsorrent7yahoo/ddxplus-capstone (public, `main` branch)

## Quick start

```powershell
git clone https://github.com/dsorrent7yahoo/ddxplus-capstone.git
cd ddxplus-capstone
python -m pip install pandas numpy scipy scikit-learn matplotlib transformers torch ipykernel "strawberry-graphql[fastapi]" fastapi uvicorn
python capstone_api.py serve --selftest        # downloads validate.csv on first run, then serves on http://127.0.0.1:8000
```

Open http://127.0.0.1:8000/ for the dashboard and http://127.0.0.1:8000/graphql for the GraphQL endpoint. The dashboard is not committed pre-built (`dashboard/dist` is git-ignored), so build it once with `cd dashboard; npm install; npm run build`; until then `/` shows a landing page.

## What the notebook does

1. Frames the business problem and key questions (sections 1-7).
2. Prepares DDXPlus metadata, decodes evidence codes and builds a question catalog (sections 8-9).
3. Audits the data, verifies feature provenance and flags leakage (12.1).
4. Tests the five business questions and saves charts (12.2).
5. Evaluates leakage-safe models on held-out data (12.3).
6. Builds a local LLM, a synthetic patient and an information-gain question agent, then evaluates them (12.4-12.6b).
7. Generates a summary, recommendations and a 10-slide deck (12.7).

Each results block in section 12 is followed by a written summary of what the numbers mean.

## Files

| File or folder | Description |
|---|---|
| `DataAnalytics-Capstone.ipynb` | The full project: proposal, data preparation, analysis, models, agent and deck generation |
| `ddxplus_validate_profiled.csv` | Profiled validation data: `AGE`, `SEX`, `PATHOLOGY`, `INITIAL_EVIDENCE`, `question_count`, `binary_symptom_count`, `top_diag_prob` |
| `release_evidences.json` | Evidence metadata: question text, answer meanings, data types, antecedent flags |
| `release_conditions.json` | Condition metadata: ICD-10 identifiers, severity, linked symptoms and antecedents |
| `validate.csv` | Full DDXPlus validation split with `EVIDENCES` and `DIFFERENTIAL_DIAGNOSIS` (about 83 MB); downloaded automatically from Hugging Face (`aai530-group6/ddxplus`) when missing |
| `llm_flan_t5_small/` | Local LLM (about 300 MB) saved by `build_llm()`; safe to delete and rebuild |
| `capstone_outputs/` | Four charts, `capstone_summary.md` (answers to Q1-Q5), `capstone_deck.md` (Marp slides) and the latest `selftest_report*.html` |
| `capstone_api.py` | GraphQL server (FastAPI + Strawberry) and command-line runner: the notebook's analyses as API operations, plus a self-test |
| `dashboard/` | Accessible, responsive Preact + TypeScript dashboard that calls the GraphQL API |
| `.gitignore` | Keeps `validate.csv`, `llm_flan_t5_small/`, `dashboard/node_modules`, `dashboard/dist`, self-test HTML reports and scratch files out of GitHub |

The GitHub repository does not contain `validate.csv`, `llm_flan_t5_small/`, `node_modules` or `dist`. The first two are re-created automatically (download and `build_llm()`); the last two by `npm install` and `npm run build`.

## Data and provenance

The profiled CSV and `validate.csv` have 132,448 rows, 49 pathologies and 223 evidence questions. The notebook verifies that rows align and that the profiled columns are derived from the full file:

- `question_count` is the number of `EVIDENCES` items (recorded evidence, not a log of questions asked).
- `binary_symptom_count` counts `EVIDENCES` items without `_@_`.
- `top_diag_prob` is the largest probability in `DIFFERENTIAL_DIAGNOSIS`.

Only `AGE`, `SEX` and `INITIAL_EVIDENCE` are known before follow-up questions, so models use only those. The other columns are leaky and are used for analysis only. Class imbalance is large (309x between the largest and smallest pathology), so splits are stratified.

## Key results

Full-data tests use all 132,448 patients; models and the agent are scored on held-out patients.

| Question | Result |
|---|---|
| Q1: does question count differ by pathology? | Yes. Pathology explains about 94% of the variance (Kruskal-Wallis p < 0.001); means run from 4.5 to 35.9 items. |
| Q2: are binary symptoms associated with question count? | Yes, moderately: Spearman rho = 0.62, about 1.63 items per symptom (R2 = 0.38). Partly mechanical, because `question_count` includes the binary items. |
| Q3: do demographic patterns vary? | Statistically yes, practically small: Cramer's V = 0.03 (sex) and 0.12 (age); adjusted for pathology, sex shifts length by 0.16 items and age by 0.007 per decade. |
| Q4: how does top diagnosis probability behave? | Poorly calibrated: mean 0.31 but 73% correct (ECE 0.43, AUC 0.55); reliable only at 0.8 or above (98.6% correct). |
| Q5: can leakage-safe models predict complexity or pathology? | Partly: complexity R2 = 0.40 and AUC = 0.80; pathology top-1 37% (majority baseline 6.5%), top-5 73%. Leaky features inflate R2 to 0.80. |

**Question agent (1,000 held-out synthetic patients).** Choosing questions by expected information gain reached 90% confidence in 4.9 questions on average, against about 19-20 for most-frequent-first and random policies, with top-1 97.6% and top-5 99.9%. Differential recall is only about 0.43, so the differential needs work before it can be used. These figures reflect a near-deterministic synthetic simulator and one random seed.

**Is the LLM sufficient?** Not on its own. The small model contradicts about 11% of recorded answers, uses the wrong voice for about a third, and invents or denies a symptom in about 43% of not-recorded cases. A guard and fixed templates keep every reply shown to the user faithful (0 of 300 unfaithful), but only about 43% of recorded answers keep the LLM's wording. None of the statistics, model scores or agent metrics depend on the LLM. Use a larger instruction-tuned model by changing `LLM_NAME` and rerun the reliability cell to compare.

## Running the notebook

Requirements: Python 3.10 or later with `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `transformers`, `torch` and `ipykernel`.

```powershell
python -m pip install pandas numpy scipy scikit-learn matplotlib transformers torch ipykernel
```

1. Open `DataAnalytics-Capstone.ipynb` in VS Code or Jupyter and select a Python kernel.
2. Keep the three small data files next to the notebook (or upload them in Colab when prompted).
3. Run all cells from the top. The first run downloads `validate.csv` and the LLM, so it needs internet access; the LLM reliability check takes about a minute and a half on a CPU.

Results are generated into `capstone_outputs/` and the deck can be rendered with any Marp viewer.

## Running the server and dashboard

Run these from the `DataAnalytics` folder (or pass `--data-dir`).

```powershell
python -m pip install "strawberry-graphql[fastapi]" fastapi uvicorn
python capstone_api.py                         # self-test: runs every GraphQL operation, prints tables, opens an HTML report
python capstone_api.py serve --selftest        # run the self-test, then serve (results are cached, so pages load instantly)
python capstone_api.py serve --port 8000       # serve only; analyses compute on first request
python capstone_api.py schema                  # print the GraphQL schema
python capstone_api.py run audit               # print one analysis (audit, tests, models, agent, llm-reliability, summary, all)
```

- Dashboard: `http://127.0.0.1:8000/`. GraphQL endpoint: `http://127.0.0.1:8000/graphql` (the GraphiQL explorer opens there in a browser; `--no-ide` turns it off).
- Server code: all in `capstone_api.py`. Process entry point is the `if __name__ == '__main__':` block, which calls `main()` (parses the CLI: self-test, `serve`, `schema`, `run`); `serve` ends in `uvicorn.run(create_app(), ...)`. `create_app()` builds the FastAPI app and mounts the Strawberry `GraphQLRouter` at `/graphql`. A module-level `app = create_app()` also allows `uvicorn capstone_api:app`.
- Client code: `dashboard/src/api.ts` exports `api`, the browser-side client that POSTs GraphQL documents to `/graphql`. It is not part of the server.
- Queries: `status`, `audit`, `tests`, `test(question)`, `models`, `agentEvaluation(n)`, `agentPatients`, `interview(input)`, `askPatient(input)`, `llmStatus`, `llmReliability(nPatients)`, `summary`, `deck`. Mutation: `buildLlm`.
- Every analysis returns metrics, tables (pre-formatted text cells plus numeric-column flags), charts (base64 PNG with alt text) and notes. Inputs are range-checked and unexpected errors are masked.
- `serve` hosts the built dashboard at `/` when `dashboard/dist` exists; otherwise `/` is a small landing page and `/report` shows the latest self-test report.

Build and run the dashboard:

```powershell
cd dashboard
npm install
npm run build          # type-check and bundle into dashboard/dist (served by capstone_api.py)
npm run dev            # or: Vite dev server on http://localhost:5173, proxying /graphql to port 8000
npm run lint           # ESLint with eslint-plugin-jsx-a11y
npm run a11y           # axe-core audit of every page at desktop and mobile widths (needs the server running); screenshots go to scripts/shots
```

Accessibility and responsiveness: semantic landmarks, a skip link, one `h1` per page that receives focus on navigation, labelled forms, captioned tables with row and column headers, keyboard-reachable scroll regions, charts with text descriptions, live regions for loading and errors, visible focus, 44 px touch targets, light and dark themes, reduced-motion and forced-colors support, and a collapsible menu on narrow screens. The automated audit finds no axe-core violations on any page; it does not replace a manual screen-reader check.

## Safety and limitations

- Synthetic data from one rule-based simulator; findings are associations, not clinical evidence.
- The agent assumes independent evidence and its differential is weak (recall about 0.43).
- "Not recorded" is never treated as a patient denial in replies; the agent uses it only as an observed outcome with its empirical frequency.
- The LLM only rephrases recorded facts and must never be shown as clinical information.

## Next steps

- Train and recalibrate a differential model, then re-evaluate differential recall.
- Add cross-validation, subgroup and fairness analysis.
- Try a larger LLM with the same guard, and sentence embeddings for free-text question matching.
- Persist interview sessions on the server (the GraphQL `interview` and `askPatient` operations are stateless today) and extend the Preact dashboard to use them; this is proposed, not implemented.
- Validate on real clinical data and review safety before any clinical use.

## GitHub commit and push log

Repository: https://github.com/dsorrent7yahoo/ddxplus-capstone, branch `main`, remote `origin`. Add a row after each commit and push (`git log --reverse --date=format:'%Y-%m-%d %H:%M' --pretty=format:'%h|%ad|%an|%s'`). A commit cannot contain its own hash, so the row for a README log update is added in the next commit.

| Commit | Date (local) | Author | Message | Pushed to |
|---|---|---|---|---|
| `684c4f2` | 2026-12-28 20:01 | dsorrent7yahoo | DDXPlus capstone: analysis notebook, GraphQL API with self-test, and accessible Preact dashboard | `origin/main` (new public repo) |
| `7a3f2c8` | 2026-12-28 20:09 | dsorrent7yahoo | README: add GitHub URL, quick start, repo contents and server entry points | `origin/main` |
| `2c9613d` | 2026-12-28 20:12 | dsorrent7yahoo | Add sample self-test report (local path removed) | `origin/main` |
