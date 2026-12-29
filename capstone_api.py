# Databricks notebook source
"""GraphQL server (FastAPI + Strawberry) and command-line runner for the DDXPlus capstone (the script version of DataAnalytics-Capstone.ipynb).

Run every GraphQL operation in-process, print the tables, and open an HTML report with the tables and charts (the default when no
command is given):
    python capstone_api.py test [--show browser|window|none] [--agent-n 200] [--llm-patients 10] [--build-llm]

Start the server (GraphQL at /graphql, with a GraphiQL explorer; serves the built dashboard from dashboard/dist when it exists);
add --selftest to run every operation first, which also warms the cache:
    python capstone_api.py serve --port 8000 [--selftest]

Print the GraphQL schema (SDL) for client code generation:
    python capstone_api.py schema

Run one analysis from the command line and print its tables:
    python capstone_api.py run audit|tests|models|agent|llm-reliability|summary|all

Every analysis returns the same shape: metrics, tables (columns, rows and numeric flags; cells are pre-formatted text),
charts (base64 PNG plus alt text) and notes.
Research only: the data are synthetic and nothing here is clinical advice.
"""
from __future__ import annotations

import argparse
import asyncio
import ast
import base64
import html
import io
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import strawberry
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from matplotlib.figure import Figure
from strawberry.extensions import MaskErrors, QueryDepthLimiter
from strawberry.fastapi import GraphQLRouter
from scipy import sparse, stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score,
                             top_k_accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

DISCLAIMER = 'Research only: the data are synthetic and nothing here is clinical advice.'
REQUIRED_FILES = ['release_evidences.json', 'release_conditions.json', 'ddxplus_validate_profiled.csv']
FULL_FILE = 'validate.csv'
FULL_URL = 'https://huggingface.co/datasets/aai530-group6/ddxplus/resolve/main/validate.csv'
LLM_NAME = 'google/flan-t5-small'
LLM_FOLDER = 'llm_flan_t5_small'
AGE_EDGES = [0, 4, 11, 17, 29, 44, 59, 74]
N_AGE_BINS = len(AGE_EDGES) + 1
SAFE = ['AGE', 'SEX', 'INITIAL_EVIDENCE']
LEAKY = SAFE + ['binary_symptom_count', 'top_diag_prob']
CATEGORICAL = ['SEX', 'INITIAL_EVIDENCE']
NEGATIONS = ("n't", ' not ', ' no ', ' never ', ' nothing ', ' none ', ' without ')
BLUE, ORANGE, GREEN, GREY = '#005a9c', '#b34700', '#00755e', '#595959'  # contrast-safe on white


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get('DDX_DATA_DIR') or Path(__file__).resolve().parent))
    allow_download: bool = True
    enable_ide: bool = True
    cors_origins: list[str] = field(default_factory=lambda: ['http://localhost:5173', 'http://127.0.0.1:5173'])

    @property
    def out_dir(self) -> Path:
        return self.data_dir / 'capstone_outputs'

    @property
    def llm_dir(self) -> Path:
        return self.data_dir / LLM_FOLDER


settings = Settings()


class UserError(Exception):
    """An error whose message is safe to show to API clients; any other error is masked."""


class DataUnavailable(UserError):
    """Raised when required data files are missing and cannot be downloaded."""


# ----------------------------------------------------------------------------- helpers
def parse_evidence_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    parsed = ast.literal_eval(raw)
    if not isinstance(parsed, list):
        raise ValueError('Expected a DDXPlus EVIDENCES list.')
    return [str(x) for x in parsed]


def base_code(token: Any) -> str:
    return str(token).partition('_@_')[0]


def entropy(m: np.ndarray) -> np.ndarray:
    m = np.clip(m, 1e-12, 1.0)
    return -(m * np.log(m)).sum(axis=-1)


def fmt_p(p: float) -> str:
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def _py(v: Any) -> Any:
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 6)
    return str(v)


def make_table(name: str, df: pd.DataFrame, index: bool = True, caption: str = '') -> dict:
    d = df.reset_index() if index else df
    return {'name': name, 'caption': caption or name, 'columns': [str(c) for c in d.columns],
            'rows': [[_py(v) for v in row] for row in d.itertuples(index=False, name=None)]}


def metric(label: str, value: Any) -> dict:
    return {'label': label, 'value': str(value)}


def make_payload(id_: str, title: str, metrics=(), tables=(), charts=(), notes=()) -> dict:
    return {'id': id_, 'title': title, 'disclaimer': DISCLAIMER, 'metrics': list(metrics), 'tables': list(tables),
            'charts': list(charts), 'notes': list(notes)}


def make_chart(fig: Figure, name: str, title: str, alt: str) -> dict:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130)
    data = buf.getvalue()
    settings.out_dir.mkdir(exist_ok=True)
    (settings.out_dir / f'{name}.png').write_bytes(data)
    return {'name': name, 'title': title, 'alt': alt,
            'png_base64': base64.b64encode(data).decode('ascii')}


def new_figure(width: float, height: float) -> Figure:
    return Figure(figsize=(width, height), layout='constrained')


# ----------------------------------------------------------------------------- data store
class Store:
    """Lazy, thread-safe holder of the data, fitted objects and cached results."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.loaded = False
        self.cache: dict[str, Any] = {}
        self.results: dict[str, Any] = {}
        self.llm: tuple | None = None
        self._agent: QuestionAgent | None = None

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self.lock:
            if self.loaded:
                return
            d = settings.data_dir
            missing = [n for n in REQUIRED_FILES if not (d / n).exists()]
            if missing:
                raise DataUnavailable(f'Missing data files in {d}: {", ".join(missing)}')
            full_path = d / FULL_FILE
            if not full_path.exists():
                if not settings.allow_download:
                    raise DataUnavailable(f'{FULL_FILE} not found in {d} and downloads are disabled.')
                try:
                    urllib.request.urlretrieve(FULL_URL, full_path)
                except OSError as err:
                    full_path.unlink(missing_ok=True)
                    raise DataUnavailable(f'Could not download {FULL_FILE}: {err}') from err
            self.evidences = json.loads((d / 'release_evidences.json').read_text(encoding='utf-8'))
            self.df = pd.read_csv(d / 'ddxplus_validate_profiled.csv')
            self.full_df = pd.read_csv(full_path)
            if len(self.df) != len(self.full_df):
                raise DataUnavailable('Profiled and full files have different lengths.')
            self.evid_lists = self.full_df['EVIDENCES'].map(parse_evidence_list)
            self.diff_lists = self.full_df['DIFFERENTIAL_DIAGNOSIS'].map(ast.literal_eval)
            self.top_dx = self.diff_lists.map(lambda x: max(x, key=lambda p: p[1])[0])
            self.patients = self.full_df.assign(CODES=self.evid_lists.map(lambda l: frozenset(base_code(t) for t in l)))
            self.train_idx, self.test_idx = train_test_split(
                np.arange(len(self.df)), test_size=0.2, stratify=self.df['PATHOLOGY'], random_state=42)
            self.catalog = {c: m.get('question_en') or c for c, m in self.evidences.items() if isinstance(m, dict)}
            self.catalog_codes = list(self.catalog)
            self._tfidf = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5)).fit(list(self.catalog.values()))
            self._catalog_matrix = self._tfidf.transform(list(self.catalog.values()))
            self.loaded = True

    def cached(self, key: str, fn: Callable[['Store'], Any], refresh: bool = False) -> Any:
        if not refresh and key in self.cache:
            return self.cache[key]
        with self.lock:
            if not refresh and key in self.cache:
                return self.cache[key]
            started = time.time()
            self.ensure_loaded()
            value = fn(self)
            if isinstance(value, dict):
                value['elapsed_seconds'] = round(time.time() - started, 1)
            self.cache[key] = value
            return value

    def decode(self, token: Any) -> dict:
        code, sep, answer_code = str(token).partition('_@_')
        meta = self.evidences.get(code)
        if not isinstance(meta, dict):
            return {'code': code, 'question': 'Unknown evidence code', 'answer': None}
        answer = (meta.get('value_meaning') or {}).get(answer_code) if sep else None
        if isinstance(answer, dict):
            answer = answer.get('en') or answer.get('fr')
        elif answer is None and sep:
            answer = answer_code
        return {'code': code, 'question': meta.get('question_en') or meta.get('question_fr') or code, 'answer': answer}

    def match_question(self, text: str, top: int = 3, min_similarity: float = 0.2) -> list[tuple[str, str, float]]:
        sims = (self._catalog_matrix @ self._tfidf.transform([text]).T).toarray().ravel()
        return [(self.catalog_codes[i], self.catalog[self.catalog_codes[i]], float(sims[i]))
                for i in np.argsort(-sims)[:top] if sims[i] >= min_similarity]

    def agent(self) -> 'QuestionAgent':
        with self.lock:
            self.ensure_loaded()
            if self._agent is None:
                self._agent = QuestionAgent(self.patients.iloc[self.train_idx])
            return self._agent


STORE = Store()


# ----------------------------------------------------------------------------- question agent
class SyntheticPatient:
    """Answers only from the recorded EVIDENCES; the pathology label is deliberately not stored."""

    def __init__(self, s: Store, row_idx: int) -> None:
        self.s = s
        self.age = int(s.full_df['AGE'].iat[row_idx])
        self.sex = str(s.full_df['SEX'].iat[row_idx])
        self.initial = str(s.full_df['INITIAL_EVIDENCE'].iat[row_idx])
        self._by_code: dict[str, list[str]] = {}
        for token in s.evid_lists.iat[row_idx]:
            self._by_code.setdefault(base_code(token), []).append(token)

    def has(self, code: str) -> bool:
        return code in self._by_code

    def answer(self, code: str) -> list[dict]:
        return [self.s.decode(t) for t in self._by_code.get(code, [])]


class QuestionAgent:
    """Naive-Bayes belief over pathologies; asks the unasked evidence with the largest expected information gain."""

    def __init__(self, train_patients: pd.DataFrame, alpha: float = 1.0) -> None:
        self.classes = np.array(sorted(train_patients['PATHOLOGY'].unique()))
        y = pd.Categorical(train_patients['PATHOLOGY'], categories=self.classes).codes
        n_cls = len(self.classes)
        n_c = np.bincount(y, minlength=n_cls).astype(float)
        self.log_prior = np.log((n_c + alpha) / (n_c.sum() + alpha * n_cls))
        male = (train_patients['SEX'] == 'M').to_numpy(float)
        self.p_male = (np.bincount(y, weights=male, minlength=n_cls) + alpha) / (n_c + 2 * alpha)
        age_counts = np.zeros((n_cls, N_AGE_BINS))
        np.add.at(age_counts, (y, np.digitize(train_patients['AGE'], AGE_EDGES, right=True)), 1)
        self.p_age = (age_counts + alpha) / (n_c[:, None] + alpha * N_AGE_BINS)
        code_sets = train_patients['CODES']
        self.codes = sorted({c for s in code_sets for c in s})
        self.code_idx = {c: i for i, c in enumerate(self.codes)}
        rows = np.repeat(np.arange(len(code_sets)), code_sets.map(len))
        cols = [self.code_idx[c] for s in code_sets for c in s]
        M = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(code_sets), len(self.codes)))
        onehot = sparse.csr_matrix((np.ones(len(y)), (y, np.arange(len(y)))), shape=(n_cls, len(y)))
        counts = np.asarray((onehot @ M).todense())
        self.L = ((counts + alpha) / (n_c[:, None] + 2 * alpha)).T  # P(code recorded | pathology)
        self.frequency_order = list(np.argsort(-M.sum(axis=0).A1))

    def start(self, age: int, sex: str, initial_token: str | None = None) -> dict:
        log_p = (self.log_prior + np.log(self.p_male if sex == 'M' else 1 - self.p_male)
                 + np.log(self.p_age[:, np.digitize(age, AGE_EDGES, right=True)]))
        belief = {'log_p': log_p, 'free': np.ones(len(self.codes), bool)}
        if initial_token is not None:
            self.observe(belief, base_code(initial_token), True)
        return belief

    def observe(self, belief: dict, code: str, recorded: bool) -> None:
        i = self.code_idx[code]
        belief['log_p'] = belief['log_p'] + np.log(self.L[i] if recorded else 1 - self.L[i])
        belief['free'][i] = False

    def posterior(self, belief: dict) -> np.ndarray:
        z = np.exp(belief['log_p'] - belief['log_p'].max())
        return z / z.sum()

    def next_question(self, belief: dict, policy: str = 'info_gain', rng: np.random.Generator | None = None) -> str:
        free = belief['free']
        if policy == 'random':
            return self.codes[(rng or np.random.default_rng(0)).choice(np.flatnonzero(free))]
        if policy == 'frequency':
            return self.codes[next(i for i in self.frequency_order if free[i])]
        p = self.posterior(belief)
        p_rec = np.clip(self.L @ p, 1e-9, 1 - 1e-9)
        gain = (entropy(p) - p_rec * entropy(self.L * p / p_rec[:, None])
                - (1 - p_rec) * entropy((1 - self.L) * p / (1 - p_rec)[:, None]))
        gain[~free] = -np.inf
        return self.codes[int(np.argmax(gain))]

    def differential(self, belief: dict, top: int = 5) -> list[dict]:
        p = self.posterior(belief)
        return [{'pathology': str(self.classes[i]), 'probability': round(float(p[i]), 4)} for i in np.argsort(-p)[:top]]


# ----------------------------------------------------------------------------- LLM
def llm_built() -> bool:
    return (settings.llm_dir / 'config.json').exists()


def build_llm(force: bool = False) -> Path:
    """Download the model once and store tokenizer and weights next to the project."""
    folder = settings.llm_dir
    if llm_built() and not force:
        return folder
    if not settings.allow_download:
        raise UserError('Downloads are disabled; the LLM cannot be built.')
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as err:
        raise UserError('transformers and torch are required to build the LLM.') from err
    folder.mkdir(parents=True, exist_ok=True)
    AutoTokenizer.from_pretrained(LLM_NAME).save_pretrained(folder)
    AutoModelForSeq2SeqLM.from_pretrained(LLM_NAME).save_pretrained(folder)
    return folder


def get_llm(s: Store) -> tuple:
    with s.lock:
        if s.llm is None:
            if not llm_built():
                raise UserError('The LLM is not built yet. Run the buildLlm mutation first.')
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            except ImportError as err:
                raise UserError('transformers and torch are required to use the LLM.') from err
            tokenizer = AutoTokenizer.from_pretrained(settings.llm_dir, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(settings.llm_dir, local_files_only=True).eval()
            s.llm = (tokenizer, model)
        return s.llm


def llm_generate(llm: tuple, prompt: str, max_new_tokens: int = 40) -> str:
    import torch
    tokenizer, model = llm
    inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=256)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=2, do_sample=False)
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()


def template_reply(decoded: list[dict]) -> str:
    if not decoded:
        return 'I have nothing to report about that.'
    labels = [str(d['answer']) for d in decoded if d['answer'] is not None]
    return 'Yes.' if not labels else 'Yes: ' + ', '.join(labels) + '.'


def raw_statement(llm: tuple, question: str, decoded: list[dict]) -> str:
    return llm_generate(llm, 'Turn the question and its answer into a statement that begins with "I". '
                             f'Question: {question} Answer: {template_reply(decoded)} Statement:')


def statement_ok(text: str, decoded: list[dict]) -> bool:
    """Guard: keep the recorded answer labels, speak as the patient and never add a negation."""
    labels = [str(d['answer']).lower() for d in decoded if d['answer'] is not None]
    low = text.lower()
    return (3 <= len(text) <= 200 and all(label in low for label in labels)
            and low.startswith(('i ', "i'", 'my ')) and ' you' not in low
            and not any(w in f' {low} ' for w in NEGATIONS))


def verbalize_answer(llm: tuple | None, question: str, decoded: list[dict]) -> tuple[str, str]:
    """Return (reply, source). 'Not recorded' never goes through the LLM, so it cannot become a denial."""
    fact = template_reply(decoded)
    if llm is None or not decoded:
        return fact, 'template'
    text = raw_statement(llm, question, decoded)
    return (text, 'llm') if statement_ok(text, decoded) else (fact, 'template')


# ----------------------------------------------------------------------------- analyses
def compute_audit(s: Store) -> dict:
    df, full = s.df, s.full_df
    checks = {
        'Rows align on AGE, SEX, PATHOLOGY, INITIAL_EVIDENCE': all(
            (df[c].to_numpy() == full[c].to_numpy()).all() for c in ['AGE', 'SEX', 'PATHOLOGY', 'INITIAL_EVIDENCE']),
        'question_count equals the number of EVIDENCES items': (
            s.evid_lists.map(len).to_numpy() == df['question_count'].to_numpy()).all(),
        'binary_symptom_count equals EVIDENCES items without _@_': (
            s.evid_lists.map(lambda l: sum('_@_' not in t for t in l)).to_numpy() == df['binary_symptom_count'].to_numpy()).all(),
        'top_diag_prob equals the largest DIFFERENTIAL_DIAGNOSIS probability': np.allclose(
            s.diff_lists.map(lambda d: max(p for _, p in d)).to_numpy(), df['top_diag_prob'].to_numpy()),
        'PATHOLOGY is always inside DIFFERENTIAL_DIAGNOSIS': all(
            p in {n for n, _ in d} for p, d in zip(full['PATHOLOGY'], s.diff_lists)),
        'INITIAL_EVIDENCE is always inside EVIDENCES': all(i in e for i, e in zip(full['INITIAL_EVIDENCE'], s.evid_lists)),
    }
    provenance = pd.DataFrame([
        ('AGE', 'DDXPlus patient attribute', 'yes', 'feature'),
        ('SEX', 'DDXPlus patient attribute', 'yes', 'feature'),
        ('INITIAL_EVIDENCE', 'First evidence; always a member of EVIDENCES', 'yes', 'feature'),
        ('PATHOLOGY', 'Ground-truth condition used to simulate the patient', 'no', 'target and evaluation only'),
        ('question_count', 'len(EVIDENCES): recorded evidence items, not a log of questions asked', 'no', 'outcome (complexity proxy)'),
        ('binary_symptom_count', 'EVIDENCES items without _@_', 'no', 'leakage for complexity models'),
        ('top_diag_prob', 'Largest probability in DIFFERENTIAL_DIAGNOSIS', 'no', 'outcome and calibration only'),
    ], columns=['column', 'derivation', 'known before follow-up questions', 'role'])
    counts = df['PATHOLOGY'].value_counts()
    audit = {'n_rows': len(df), 'n_pathologies': int(counts.size), 'missing_cells': int(df.isna().sum().sum()),
             'dup_profiled': int(df.duplicated().sum()), 'dup_full': int(full.duplicated().sum()),
             'min_class': (str(counts.idxmin()), int(counts.min())), 'max_class': (str(counts.idxmax()), int(counts.max())),
             'imbalance_ratio': float(counts.max() / counts.min()), 'all_checks_pass': bool(all(checks.values()))}
    s.results['audit'] = audit
    ordered = counts.sort_values()
    fig = new_figure(8, 8)
    ax = fig.subplots()
    ax.barh(ordered.index, ordered.to_numpy(), color=BLUE)
    ax.set_xlabel('Patients')
    ax.set_title('Patients per pathology')
    chart = make_chart(fig, 'chart_class_distribution', 'Patients per pathology',
                       f'Horizontal bar chart of patients per pathology. {audit["max_class"][0]} has the most with '
                       f'{audit["max_class"][1]:,} patients and {audit["min_class"][0]} the fewest with {audit["min_class"][1]}.')
    notes = [f'{audit["dup_profiled"]:,} duplicate rows in the profiled file but only {audit["dup_full"]} in the full file, '
             'so most are different patients with identical summary columns.',
             'Only age, sex and initial evidence are known before follow-up questions; the other columns are leaky.',
             f'The class imbalance is {audit["imbalance_ratio"]:.0f} to 1, so splits are stratified and macro metrics are used.']
    return make_payload('audit', 'Data audit and feature provenance', [
        metric('Patients', f'{audit["n_rows"]:,}'), metric('Pathologies', audit['n_pathologies']),
        metric('Missing cells', audit['missing_cells']), metric('Duplicate rows (profiled / full)', f'{audit["dup_profiled"]:,} / {audit["dup_full"]}'),
        metric('Largest to smallest class', f'{audit["imbalance_ratio"]:.0f} to 1'), metric('All provenance checks pass', audit['all_checks_pass'])],
        [make_table('Provenance checks', pd.DataFrame({'check': list(checks), 'verified': [bool(v) for v in checks.values()]}), index=False),
         make_table('Feature provenance', provenance, index=False)], [chart], notes)


def _cramers_v(table: pd.DataFrame) -> tuple[float, float, int, float]:
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return chi2, p, dof, float(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1))))


def compute_tests(s: Store) -> dict:
    df = s.df
    work = df.assign(top_correct=(s.top_dx.to_numpy() == df['PATHOLOGY'].to_numpy()),
                     non_binary_count=df['question_count'] - df['binary_symptom_count'])
    n = len(work)
    by_path = work.groupby('PATHOLOGY')['question_count'].agg(['mean', 'std', 'size']).sort_values('mean', ascending=False)
    groups = [g.to_numpy() for _, g in work.groupby('PATHOLOGY')['question_count']]
    k = len(groups)
    H, p_kw = stats.kruskal(*groups)
    F, p_f = stats.f_oneway(*groups)
    grand = work['question_count'].mean()
    eta2 = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / ((work['question_count'] - grand) ** 2).sum()
    q1 = {'H': H, 'p_kw': p_kw, 'F': F, 'p_f': p_f, 'eta2': eta2, 'eps2': (H - k + 1) / (n - k), 'k': k,
          'low': (str(by_path.index[-1]), float(by_path['mean'].iloc[-1])), 'high': (str(by_path.index[0]), float(by_path['mean'].iloc[0])),
          'top5': ', '.join(f'{name} {mean:.1f}' for name, mean in by_path['mean'].head(5).items())}
    top12 = by_path.head(12).iloc[::-1]
    fig = new_figure(9, 6)
    ax = fig.subplots()
    ax.barh(top12.index, top12['mean'], xerr=1.96 * top12['std'] / np.sqrt(top12['size']), color=BLUE, capsize=3)
    ax.set_xlim(left=0)
    ax.set_xlabel('Mean question count (95% confidence interval)')
    ax.set_title(f'Question count by pathology (top 12 of {k})')
    q1_chart = make_chart(fig, 'chart_question_count_by_pathology', 'Question count by pathology',
                          f'Horizontal bars of mean question count for the 12 highest pathologies, starting at zero. '
                          f'{q1["high"][0]} is highest at {q1["high"][1]:.1f}; the lowest of all {k} is {q1["low"][0]} at {q1["low"][1]:.1f}.')
    q1_payload = make_payload('q1', 'Q1: Does question count differ by pathology?', [
        metric('Kruskal-Wallis H', f'{H:,.0f} (p {fmt_p(p_kw)})'), metric('ANOVA F', f'{F:,.0f} (p {fmt_p(p_f)})'),
        metric('Variance explained (eta squared)', f'{eta2:.2f}'), metric('Lowest mean', f'{q1["low"][0]} {q1["low"][1]:.1f}'),
        metric('Highest mean', f'{q1["high"][0]} {q1["high"][1]:.1f}')],
        [make_table('Mean question count by pathology', by_path.rename(columns={'size': 'patients'}).round(2))],
        [q1_chart], [f'Yes. Pathology explains about {eta2:.0%} of the variation in question count, so interview length is driven almost entirely by the condition.'])

    rho, p_rho = stats.spearmanr(work['binary_symptom_count'], work['question_count'])
    lr = stats.linregress(work['binary_symptom_count'], work['question_count'])
    rho_nb, _ = stats.spearmanr(work['binary_symptom_count'], work['non_binary_count'])
    q2 = {'rho': rho, 'slope': lr.slope, 'intercept': lr.intercept, 'r2': lr.rvalue ** 2, 'rho_nonbinary': rho_nb}
    fig = new_figure(8, 5)
    ax = fig.subplots()
    ax.hexbin(work['binary_symptom_count'], work['question_count'], gridsize=30, cmap='Blues', mincnt=1)
    xs = np.array([work['binary_symptom_count'].min(), work['binary_symptom_count'].max()])
    ax.plot(xs, lr.intercept + lr.slope * xs, color=ORANGE, linewidth=2.5, label=f'Regression slope {lr.slope:.2f}, Spearman {rho:.2f}')
    ax.set_xlabel('Binary symptom count')
    ax.set_ylabel('Question count')
    ax.set_title('Binary symptoms versus question count')
    ax.legend()
    q2_chart = make_chart(fig, 'chart_symptoms_vs_question_count', 'Binary symptoms versus question count',
                          f'Density plot with a rising regression line: each extra binary symptom goes with about {lr.slope:.2f} more '
                          f'recorded items; Spearman correlation {rho:.2f}.')
    q2_payload = make_payload('q2', 'Q2: Are binary symptom counts associated with question counts?', [
        metric('Spearman rho', f'{rho:.2f} (p {fmt_p(p_rho)})'), metric('Slope', f'{lr.slope:.2f} items per symptom'),
        metric('R squared', f'{lr.rvalue ** 2:.2f}'), metric('Rho against non-binary items', f'{rho_nb:.2f}')],
        [], [q2_chart], ['Yes, moderately. Part of the link is built in because question_count already contains the binary items; '
                         f'against the non-binary items the correlation falls to {rho_nb:.2f}.'])

    sex_chi2, sex_p, _, sex_v = _cramers_v(pd.crosstab(work['PATHOLOGY'], work['SEX']))
    age_group = pd.cut(work['AGE'], [-1, 4, 11, 17, 29, 44, 59, 74, 200])
    age_chi2, age_p, _, age_v = _cramers_v(pd.crosstab(work['PATHOLOGY'], age_group))
    X = pd.get_dummies(work[['PATHOLOGY', 'SEX']], drop_first=True, dtype=float)
    X.insert(0, 'age_per_10y', work['AGE'] / 10)
    X.insert(0, 'const', 1.0)
    y = work['question_count'].to_numpy(float)
    beta = np.linalg.lstsq(X.to_numpy(), y, rcond=None)[0]
    resid = y - X.to_numpy() @ beta
    dof = n - X.shape[1]
    se = np.sqrt(np.diag(resid @ resid / dof * np.linalg.inv(X.to_numpy().T @ X.to_numpy())))
    p_adj = 2 * stats.t.sf(np.abs(beta / se), dof)
    adj = pd.DataFrame({'coefficient': beta, 'standard error': se, 'p value': p_adj}, index=X.columns).loc[['age_per_10y', 'SEX_M']]
    r2_adj = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    q3 = {'sex_v': sex_v, 'sex_p': sex_p, 'age_v': age_v, 'age_p': age_p, 'r2_adj': r2_adj,
          'age_coef': float(adj.loc['age_per_10y', 'coefficient']), 'age_p_adj': float(adj.loc['age_per_10y', 'p value']),
          'sex_coef': float(adj.loc['SEX_M', 'coefficient']), 'sex_p_adj': float(adj.loc['SEX_M', 'p value'])}
    means = work.groupby([age_group.rename('age group'), 'SEX'], observed=True)['question_count'].mean().unstack()
    q3_payload = make_payload('q3', 'Q3: Do demographic patterns vary?', [
        metric('Pathology by sex (Cramer V)', f'{sex_v:.2f} (p {fmt_p(sex_p)})'), metric('Pathology by age group (Cramer V)', f'{age_v:.2f} (p {fmt_p(age_p)})'),
        metric('Adjusted effect of male sex', f'{q3["sex_coef"]:.2f} items'), metric('Adjusted effect per decade of age', f'{q3["age_coef"]:.3f} items'),
        metric('Adjusted model R squared', f'{r2_adj:.2f}')],
        [make_table('Regression adjusted for pathology', adj.assign(**{'p value': adj['p value'].map(fmt_p)}).round(4)),
         make_table('Mean question count by age group and sex', means.round(2), caption='Mean question count by age group (rows) and sex (columns)')],
        [], ['Statistically yes but practically small: given the condition, sex and age change interview length by well under one item. '
             'With 132,448 rows almost any difference is significant, so effect sizes matter more than p values.'])

    tp = work['top_diag_prob'].to_numpy()
    hit = work['top_correct'].to_numpy(float)
    cal = (work.assign(bin=pd.cut(tp, [0, .1, .2, .3, .4, .5, .6, .8, 1.0001], right=False))
           .groupby('bin', observed=True).agg(confidence=('top_diag_prob', 'mean'), accuracy=('top_correct', 'mean'), patients=('top_correct', 'size')))
    ece = float((cal['patients'] / cal['patients'].sum() * (cal['confidence'] - cal['accuracy']).abs()).sum())
    rho_tp, _ = stats.spearmanr(tp, work['question_count'])
    q4 = {'mean_conf': float(tp.mean()), 'accuracy': float(hit.mean()), 'ece': ece, 'brier': float(((tp - hit) ** 2).mean()),
          'auc': float(roc_auc_score(hit, tp)), 'rho_qc': float(rho_tp), 'hi_conf': float(cal['accuracy'].iloc[-1])}
    fig = new_figure(6, 6)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], '--', color=GREY, label='Perfect calibration')
    ax.plot(cal['confidence'], cal['accuracy'], 'o-', color=GREEN, linewidth=2.5, label='Top diagnosis vs PATHOLOGY')
    ax.set_xlabel('Top diagnosis probability')
    ax.set_ylabel('Share where top diagnosis equals PATHOLOGY')
    ax.set_title(f'Calibration of top_diag_prob (ECE {ece:.2f})')
    ax.legend()
    q4_chart = make_chart(fig, 'chart_calibration', 'Calibration of the top diagnosis probability',
                          f'Calibration curve far above the diagonal for probabilities below 0.8, meaning the probability is too low. '
                          f'Mean probability {q4["mean_conf"]:.2f} against {q4["accuracy"]:.0%} correct; expected calibration error {ece:.2f}.')
    q4_payload = make_payload('q4', 'Q4: How does top diagnosis probability behave?', [
        metric('Mean top probability', f'{q4["mean_conf"]:.2f}'), metric('Top diagnosis equals PATHOLOGY', f'{q4["accuracy"]:.0%}'),
        metric('Expected calibration error', f'{ece:.2f}'), metric('Discrimination (ROC AUC)', f'{q4["auc"]:.2f}'),
        metric('Correct when probability is 0.8 or more', f'{q4["hi_conf"]:.1%}')],
        [make_table('Calibration by probability bin', cal.round(3))], [q4_chart],
        ['Poorly calibrated: below 0.8 the probability is far too low and barely separates right from wrong cases. It is not a confidence score.'])
    s.results.update({'q1': q1, 'q2': q2, 'q3': q3, 'q4': q4})
    return {'q1': q1_payload, 'q2': q2_payload, 'q3': q3_payload, 'q4': q4_payload}


def compute_models(s: Store) -> dict:
    df = s.df
    train, test = df.iloc[s.train_idx], df.iloc[s.test_idx]

    def linear_prep(cols):
        cats = [c for c in cols if c in CATEGORICAL]
        return ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), cats),
                                  ('num', StandardScaler(), [c for c in cols if c not in CATEGORICAL])])

    def tree_model(cls, cols):
        cats = [c for c in cols if c in CATEGORICAL]
        prep = ColumnTransformer([('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan), cats),
                                  ('num', 'passthrough', [c for c in cols if c not in CATEGORICAL])])
        return make_pipeline(prep, cls(categorical_features=list(range(len(cats))), random_state=0))

    reg_specs = [('Mean baseline', DummyRegressor(), SAFE),
                 ('Ridge (safe features)', make_pipeline(linear_prep(SAFE), Ridge(alpha=1.0)), SAFE),
                 ('Gradient boosting (safe features)', tree_model(HistGradientBoostingRegressor, SAFE), SAFE),
                 ('Gradient boosting (leaky features)', tree_model(HistGradientBoostingRegressor, LEAKY), LEAKY)]
    reg_rows = []
    for name, est, cols in reg_specs:
        est.fit(train[cols], train['question_count'])
        pred = est.predict(test[cols])
        reg_rows.append({'model': name, 'R squared': r2_score(test['question_count'], pred),
                         'mean absolute error': mean_absolute_error(test['question_count'], pred)})
    reg = pd.DataFrame(reg_rows).set_index('model')

    q75 = train['question_count'].quantile(0.75)
    clf_specs = [('Prior baseline', DummyClassifier(strategy='prior'), SAFE),
                 ('Logistic regression (safe features)', make_pipeline(linear_prep(SAFE), LogisticRegression(max_iter=300)), SAFE),
                 ('Gradient boosting (safe features)', tree_model(HistGradientBoostingClassifier, SAFE), SAFE),
                 ('Gradient boosting (leaky features)', tree_model(HistGradientBoostingClassifier, LEAKY), LEAKY)]
    clf_rows = []
    for name, est, cols in clf_specs:
        est.fit(train[cols], train['question_count'] > q75)
        clf_rows.append({'model': name, 'ROC AUC': roc_auc_score(test['question_count'] > q75, est.predict_proba(test[cols])[:, 1])})
    clf = pd.DataFrame(clf_rows).set_index('model')

    path_rows = []
    for name, est in [('Majority-class baseline', DummyClassifier(strategy='most_frequent')),
                      ('Logistic regression (safe features)', make_pipeline(linear_prep(SAFE), LogisticRegression(max_iter=300)))]:
        est.fit(train[SAFE], train['PATHOLOGY'])
        pred, proba = est.predict(test[SAFE]), est.predict_proba(test[SAFE])
        labels = est.classes_ if hasattr(est, 'classes_') else est[-1].classes_
        path_rows.append({'model': name, 'accuracy': accuracy_score(test['PATHOLOGY'], pred),
                          'macro F1': f1_score(test['PATHOLOGY'], pred, average='macro'),
                          'top-3 accuracy': top_k_accuracy_score(test['PATHOLOGY'], proba, k=3, labels=labels),
                          'top-5 accuracy': top_k_accuracy_score(test['PATHOLOGY'], proba, k=5, labels=labels)})
    path = pd.DataFrame(path_rows).set_index('model')
    s.results['q5'] = {'reg': reg, 'clf': clf, 'path': path, 'test_size': len(test)}

    fig = new_figure(8, 4.5)
    ax = fig.subplots()
    ax.bar(range(len(reg)), reg['R squared'], color=[GREY, BLUE, BLUE, ORANGE])
    ax.set_xticks(range(len(reg)), [i.replace(' (', '\n(') for i in reg.index], fontsize=8)
    ax.set_ylabel('R squared on held-out patients')
    ax.set_title('Leaky features inflate the fit')
    gb, lk, lg = 'Gradient boosting (safe features)', 'Gradient boosting (leaky features)', 'Logistic regression (safe features)'
    chart = make_chart(fig, 'chart_models_leakage', 'Held-out R squared by model',
                       f'Bar chart of held-out R squared for predicting question count. Safe-feature models reach about '
                       f'{reg.loc[gb, "R squared"]:.2f}; the leaky model reaches {reg.loc[lk, "R squared"]:.2f}.')
    return make_payload('models', 'Q5: Can leakage-safe models predict complexity or pathology?', [
        metric('Held-out patients', f'{len(test):,}'), metric('Complexity R squared (safe)', f'{reg.loc[gb, "R squared"]:.2f}'),
        metric('High-complexity ROC AUC (safe)', f'{clf.loc[gb, "ROC AUC"]:.2f}'), metric('Complexity R squared (leaky)', f'{reg.loc[lk, "R squared"]:.2f}'),
        metric('Pathology top-1 / top-5', f'{path.loc[lg, "accuracy"]:.0%} / {path.loc[lg, "top-5 accuracy"]:.0%}')],
        [make_table('Question count regression', reg.round(3)), make_table('High-complexity classification (top quartile)', clf.round(3)),
         make_table('Pathology prediction from start-of-interview features', path.round(3))], [chart],
        ['Age, sex and initial evidence explain about 40% of interview length, which agrees with Q1: the condition drives length.',
         'The leaky columns are computed from the full evidence, so models using them look accurate but are unusable at the start of an interview.',
         'One stratified split without cross-validation on synthetic data.'])


def _score(snapshots: np.ndarray, true_idx: np.ndarray, diff_sets: list[list[int]]) -> dict:
    order = np.argsort(-snapshots, axis=2)
    top1 = order[:, :, 0] == true_idx[:, None]
    top5 = (order[:, :, :5] == true_idx[:, None, None]).any(axis=2)
    ddr = np.empty(top1.shape)
    for i, members in enumerate(diff_sets):
        ddr[i] = np.isin(order[i, :, :len(members)], members).sum(axis=1) / len(members)
    return {'top1': top1, 'top5': top5, 'ddr': ddr, 'conf': snapshots.max(axis=2)}


def compute_agent_eval(s: Store, n: int = 1000, max_q: int = 30, stop_at: float = 0.9) -> dict:
    agent = s.agent()
    eval_idx = np.random.default_rng(7).choice(s.test_idx, min(n, len(s.test_idx)), replace=False)
    class_pos = {c: i for i, c in enumerate(agent.classes)}
    true_idx = np.array([class_pos[p] for p in s.full_df['PATHOLOGY'].to_numpy()[eval_idx]])
    diff_sets = [[class_pos[name] for name, _ in s.diff_lists.iat[i]] for i in eval_idx]
    patients = [SyntheticPatient(s, int(i)) for i in eval_idx]
    scores = {}
    for policy in ['info_gain', 'frequency', 'random']:
        rng = np.random.default_rng(11)
        snaps = []
        for p in patients:
            belief = agent.start(p.age, p.sex, p.initial)
            rows = [agent.posterior(belief)]
            for _ in range(max_q):
                code = agent.next_question(belief, policy, rng)
                agent.observe(belief, code, p.has(code))
                rows.append(agent.posterior(belief))
            snaps.append(rows)
        scores[policy] = _score(np.array(snaps), true_idx, diff_sets)
    B = np.array([[p.has(c) for c in agent.codes] for p in patients], float)
    prior = np.array([agent.start(p.age, p.sex)['log_p'] for p in patients])
    full_log_p = prior + B @ np.log(agent.L) + (1 - B) @ np.log(1 - agent.L)
    full_post = np.exp(full_log_p - full_log_p.max(axis=1, keepdims=True))
    full_score = _score((full_post / full_post.sum(axis=1, keepdims=True))[:, None, :], true_idx, diff_sets)
    full_ref = {'top-1': float(full_score['top1'].mean()), 'top-5': float(full_score['top5'].mean()),
                'differential recall': float(full_score['ddr'].mean())}

    budget = pd.DataFrame([{'policy': pol, 'questions': q, 'top-1': sc['top1'][:, q].mean(), 'top-5': sc['top5'][:, q].mean(),
                            'differential recall': sc['ddr'][:, q].mean()}
                           for pol, sc in scores.items() for q in [0, 5, 10, 15, 20, 30] if q <= max_q])
    stop_rows = []
    for pol, sc in scores.items():
        reached = sc['conf'] >= stop_at
        stop = np.where(reached.any(axis=1), reached.argmax(axis=1), max_q)
        at = np.arange(len(patients))
        stop_rows.append({'policy': pol, 'mean questions': stop.mean(), 'top-1': sc['top1'][at, stop].mean(),
                          'top-5': sc['top5'][at, stop].mean(), 'differential recall': sc['ddr'][at, stop].mean(),
                          'stopped early': reached.any(axis=1).mean()})
    stop_table = pd.DataFrame(stop_rows).set_index('policy')
    s.results['agent'] = {'budget': budget, 'stop': stop_table, 'full': full_ref, 'n': len(patients), 'max_q': max_q, 'stop_at': stop_at}

    fig = new_figure(10, 4.2)
    axes = fig.subplots(1, 2)
    styles = {'info_gain': (BLUE, '-', 'Information gain'), 'frequency': (ORANGE, '--', 'Most frequent first'), 'random': (GREY, ':', 'Random')}
    for pol, sc in scores.items():
        color, ls, label = styles[pol]
        axes[0].plot(range(max_q + 1), sc['top5'].mean(axis=0), color=color, linestyle=ls, linewidth=2.5, label=label)
        axes[1].plot(range(max_q + 1), sc['ddr'].mean(axis=0), color=color, linestyle=ls, linewidth=2.5, label=label)
    axes[0].set_title('Pathology in top 5')
    axes[1].set_title('Differential recall')
    for ax in axes:
        ax.set_xlabel('Questions asked')
        ax.set_ylim(0, 1)
        ax.legend()
    ig, fq, rd = stop_table.loc['info_gain'], stop_table.loc['frequency'], stop_table.loc['random']
    after5 = scores['info_gain']['top5'][:, min(5, max_q)].mean()
    chart = make_chart(fig, 'chart_agent_policies', 'Question policies compared',
                       f'Two line charts over 0 to {max_q} questions. The information gain policy has the true pathology in its top 5 for '
                       f'{after5:.0%} of patients after 5 questions; the other policies are far lower. '
                       f'Differential recall stays near {ig["differential recall"]:.2f} for every policy.')
    return make_payload('agent', 'Question agent evaluation on held-out synthetic patients', [
        metric('Held-out patients', f'{len(patients):,}'), metric(f'Questions to reach {stop_at:.0%} confidence (information gain)', f'{ig["mean questions"]:.1f}'),
        metric('Most-frequent-first / random', f'{fq["mean questions"]:.1f} / {rd["mean questions"]:.1f}'),
        metric('Top-1 / top-5 (information gain)', f'{ig["top-1"]:.1%} / {ig["top-5"]:.1%}'), metric('Differential recall', f'{ig["differential recall"]:.2f}'),
        metric('Reference with all evidence observed (top-1)', f'{full_ref["top-1"]:.1%}')],
        [make_table('Stopping at the confidence threshold', stop_table.round(3)),
         make_table('Accuracy after a fixed number of questions', budget.round(3), index=False)], [chart],
        ['Choosing questions by expected information gain is much more efficient than fixed or random order.',
         'Differential recall is limited by the Naive-Bayes differential itself, not by the questions asked.',
         'Accuracies reflect a near-deterministic synthetic simulator, one random seed and independent-evidence assumptions; they are not clinical performance.'])


def compute_llm_reliability(s: Store, n_patients: int = 30) -> dict:
    llm = get_llm(s)
    rng = np.random.default_rng(3)
    recorded, missing = [], []
    for i in rng.choice(s.test_idx, n_patients, replace=False):
        p = SyntheticPatient(s, int(i))
        recorded += [(p, c) for c in p._by_code if c in s.catalog][:3]
        missing += [(p, c) for c in rng.permutation(s.catalog_codes) if not p.has(c)][:2]
    rec_rows, unfaithful = [], 0
    for p, code in recorded:
        decoded = p.answer(code)
        text = raw_statement(llm, s.catalog[code], decoded)
        low = f' {text.lower()} '
        labels = [str(d['answer']).lower() for d in decoded if d['answer'] is not None]
        ok = statement_ok(text, decoded)
        rec_rows.append({'negates the fact': any(w in low for w in NEGATIONS), 'drops answer detail': bool(labels) and not all(l in low for l in labels),
                         'wrong voice': not low.strip().startswith(('i ', "i'", 'my ')) or ' you' in low, 'passes the guard': ok})
        final = text if ok else template_reply(decoded)
        unfaithful += not (final == template_reply(decoded) or statement_ok(final, decoded))
    miss_rows = []
    for p, code in missing:
        low = f' {raw_statement(llm, s.catalog[code], []).lower()} '
        neutral = 'report' in low
        miss_rows.append({'asserts the symptom': not neutral and not any(w in low for w in NEGATIONS),
                          'denies the symptom': not neutral and any(w in low for w in NEGATIONS)})
    stem = re.compile(r'^(do|have|are|is|did|does|were|was|can|could)\s+you\s+(have\s+|been\s+)?', re.I)
    queries = {c: ' '.join(stem.sub('', q).rstrip('?').split()[:4]) for c, q in s.catalog.items()}
    hits = [[m[0] for m in s.match_question(t, top=3, min_similarity=0)] for t in queries.values()]
    top1 = float(np.mean([h[0] == c for h, c in zip(hits, queries)]))
    top3 = float(np.mean([c in h for h, c in zip(hits, queries)]))
    rec_rate, miss_rate = pd.DataFrame(rec_rows).mean(), pd.DataFrame(miss_rows).mean()
    table = pd.concat([rec_rate.rename('share of raw output').to_frame().assign(case='recorded answers'),
                       miss_rate.rename('share of raw output').to_frame().assign(case='not-recorded answers')])
    table.index.name = 'behaviour'
    table['share of raw output'] = table['share of raw output'].map('{:.0%}'.format)
    return make_payload('llm_reliability', 'Is the LLM reliable enough?', [
        metric('Model', LLM_NAME), metric('Recorded answers tested', len(recorded)), metric('Not-recorded answers tested', len(missing)),
        metric('Raw LLM phrasing that passes the guard', f'{rec_rate["passes the guard"]:.0%}'),
        metric('Raw LLM invents or denies a not-recorded symptom', f'{miss_rate.sum():.0%}'),
        metric('Unfaithful replies after the guard', f'{unfaithful} of {len(recorded) + len(missing)}'),
        metric('Free-text question matching (top-1 / top-3)', f'{top1:.0%} / {top3:.0%}')],
        [make_table('Raw LLM behaviour before the guard', table[['case', 'share of raw output']])], [],
        ['Not sufficient on its own: the small model contradicts, drops detail or speaks in the wrong voice often, and cannot be trusted with not-recorded answers.',
         'Acceptable only as a guarded phrasing layer: the guard and fixed templates keep every shown reply faithful.',
         'No statistic, model score or agent metric depends on the LLM. Use a larger model and rerun this check to compare. Never present LLM output as clinical information.'])


def compute_summary(s: Store) -> dict:
    s.cached('tests', compute_tests)
    s.cached('models', compute_models)
    s.cached('agent:1000', lambda st: compute_agent_eval(st, 1000))
    s.cached('audit', compute_audit)
    r = s.results
    q1, q2, q3, q4, q5, ag, au = (r[k] for k in ['q1', 'q2', 'q3', 'q4', 'q5', 'agent', 'audit'])
    reg, clf, path, stop = q5['reg'], q5['clf'], q5['path'], ag['stop']
    gb, lk, lg, base = 'Gradient boosting (safe features)', 'Gradient boosting (leaky features)', 'Logistic regression (safe features)', 'Majority-class baseline'
    ig, fq, rd = stop.loc['info_gain'], stop.loc['frequency'], stop.loc['random']
    answers = [
        {'id': 'Q1', 'question': 'Does question count differ by pathology?',
         'answer': f"Yes. Kruskal-Wallis H={q1['H']:,.0f} (p {fmt_p(q1['p_kw'])}); pathology explains {q1['eta2']:.0%} of the variance. "
                   f"Means run from {q1['low'][0]} {q1['low'][1]:.1f} to {q1['high'][0]} {q1['high'][1]:.1f}.",
         'meaning': 'Interview length is driven almost entirely by the condition.'},
        {'id': 'Q2', 'question': 'Are binary symptom counts associated with question counts?',
         'answer': f"Yes, moderately. Spearman rho={q2['rho']:.2f}; each binary symptom goes with about {q2['slope']:.2f} more recorded items (R squared {q2['r2']:.2f}).",
         'meaning': f"Partly built in, because question_count contains the binary items; against the non-binary items rho is {q2['rho_nonbinary']:.2f}."},
        {'id': 'Q3', 'question': 'Do demographic patterns vary?',
         'answer': f"Statistically yes, practically small. Cramer's V is {q3['sex_v']:.2f} for sex and {q3['age_v']:.2f} for age. After adjusting for pathology, "
                   f"males have {abs(q3['sex_coef']):.2f} fewer items and each decade of age adds {q3['age_coef']:.3f}.",
         'meaning': 'Demographics shift which conditions occur, not how long a given condition takes to record.'},
        {'id': 'Q4', 'question': 'How does top diagnosis probability behave?',
         'answer': f"Poorly calibrated. Mean top probability is {q4['mean_conf']:.2f}, yet the top diagnosis equals PATHOLOGY in {q4['accuracy']:.0%} of cases "
                   f"(ECE {q4['ece']:.2f}, AUC {q4['auc']:.2f}); only probabilities of 0.8 or more are reliable ({q4['hi_conf']:.1%} correct).",
         'meaning': 'top_diag_prob is a property of the rule-based differential, not a confidence score.'},
        {'id': 'Q5', 'question': 'Can leakage-safe baseline models predict complexity or pathology?',
         'answer': f"Yes, partly. With safe features complexity R squared={reg.loc[gb, 'R squared']:.2f} and high-complexity AUC={clf.loc[gb, 'ROC AUC']:.2f}; "
                   f"pathology top-1 {path.loc[lg, 'accuracy']:.0%} (baseline {path.loc[base, 'accuracy']:.1%}), top-5 {path.loc[lg, 'top-5 accuracy']:.0%}.",
         'meaning': f"Leaky features inflate complexity to R squared={reg.loc[lk, 'R squared']:.2f}, so they must not be used."}]
    agent_line = (f"The information-gain agent needed {ig['mean questions']:.1f} questions on average to reach {ag['stop_at']:.0%} confidence "
                  f"(most-frequent-first {fq['mean questions']:.1f}, random {rd['mean questions']:.1f}) with top-1 {ig['top-1']:.1%} and top-5 {ig['top-5']:.1%}. "
                  f"Differential recall is {ig['differential recall']:.2f} (all-evidence reference {ag['full']['differential recall']:.2f}).")
    recommendations = [
        f"Investigate the longest interviews first ({q1['top5']}); they dominate interview length.",
        'Use only start-of-interview features (age, sex, initial evidence) in predictive baselines; keep binary_symptom_count and top_diag_prob out of them.',
        f"Pilot adaptive questioning on complete DDXPlus evidence: the information-gain agent reached {ag['stop_at']:.0%} confidence in {ig['mean questions']:.1f} questions versus {fq['mean questions']:.1f} for fixed order.",
        f"Improve the differential before using it: recall is {ig['differential recall']:.2f}; train a differential model and recalibrate probabilities.",
        'Before any clinical claim, validate on real clinical data and review safety, calibration and subgroup behaviour. Research only.']
    markdown = ('## Answers to the key business questions\n\n' + f"Full-data tests use {au['n_rows']:,} synthetic patients; models and the agent are scored on held-out patients. Research only.\n\n"
                '| Question | Answer | What it means |\n|---|---|---|\n' + '\n'.join(f"| **{a['id']}** | {a['answer']} | {a['meaning']} |" for a in answers)
                + f'\n\n**Question agent (synthetic data).** {agent_line}\n\n### Recommendations\n' + '\n'.join(f'{i}. {t}' for i, t in enumerate(recommendations, 1)) + '\n')
    slides = [
        '# DDXPlus Medical AI Capstone\n\nCan start-of-interview information predict interview length and guide adaptive questioning?\n\n*Research only: synthetic data, no clinical claims.*',
        '## Business question\n\nDecision-maker: the development team.\n\n- Which cases need long interviews?\n- Can an agent ask fewer, better questions?',
        f"## Data\n\n- {au['n_rows']:,} synthetic patients, {au['n_pathologies']} pathologies, 223 evidence questions\n- Profiled CSV joined to the full DDXPlus validation split; provenance verified\n- question_count = recorded evidence items",
        f"## Cleaning and audit\n\n- No missing values; {au['dup_full']} duplicate patients in the full file\n- Label imbalance {au['imbalance_ratio']:.0f}x: stratified splits\n- Leakage: question_count, binary_symptom_count and top_diag_prob are derived from the full evidence",
        f"## Statistical tests\n\n- Q1 pathology effect: eta2={q1['eta2']:.2f}\n- Q2 symptoms vs items: rho={q2['rho']:.2f}\n- Q3 demographics: small (V={q3['sex_v']:.2f} sex, {q3['age_v']:.2f} age)\n- Q4 top probability: ECE {q4['ece']:.2f}",
        '## Charts\n\n![w:420](chart_question_count_by_pathology.png) ![w:380](chart_symptoms_vs_question_count.png) ![w:380](chart_calibration.png)',
        f"## Models (held-out) and question agent\n\n- Complexity R2 {reg.loc[gb, 'R squared']:.2f}, AUC {clf.loc[gb, 'ROC AUC']:.2f} with safe features; leaky features give R2 {reg.loc[lk, 'R squared']:.2f} (do not use)\n"
        f"- Pathology top-1 {path.loc[lg, 'accuracy']:.0%}, top-5 {path.loc[lg, 'top-5 accuracy']:.0%}\n- {agent_line}\n\n![w:620](chart_agent_policies.png)",
        '## Interpretation\n\n- Condition drives interview length; demographics barely matter\n- top_diag_prob is not a confidence score\n- Info-gain questioning is far more efficient than fixed order on synthetic data',
        '## Recommendations\n\n' + '\n'.join(f'{i}. {t}' for i, t in enumerate(recommendations, 1)),
        '## Next steps\n\n- Train and calibrate a differential model\n- Persist sessions behind FastAPI endpoints and connect the dashboard\n- Add subgroup and safety evaluation on real data before any clinical use']
    deck = '---\nmarp: true\npaginate: true\n---\n\n' + '\n\n---\n\n'.join(slides) + '\n'
    settings.out_dir.mkdir(exist_ok=True)
    (settings.out_dir / 'capstone_summary.md').write_text(markdown, encoding='utf-8')
    (settings.out_dir / 'capstone_deck.md').write_text(deck, encoding='utf-8')
    return {'id': 'summary', 'title': 'Answers to the key business questions', 'disclaimer': DISCLAIMER, 'answers': answers, 'agent_line': agent_line,
            'recommendations': recommendations, 'markdown': markdown, 'deck_markdown': deck}


def run_interview(s: Store, position: int, max_questions: int, use_llm: bool, policy: str, stop_at: float) -> dict:
    s.ensure_loaded()
    if position >= len(s.test_idx):
        raise UserError(f'patient_position must be below {len(s.test_idx)}.')
    llm = get_llm(s) if use_llm else None
    row_idx = int(s.test_idx[position])
    patient = SyntheticPatient(s, row_idx)
    agent = s.agent()
    belief = agent.start(patient.age, patient.sex, patient.initial)
    rng = np.random.default_rng(0)
    turns, stopped = [], False
    for turn in range(1, max_questions + 1):
        code = agent.next_question(belief, policy, rng)
        decoded = patient.answer(code)
        reply, source = verbalize_answer(llm, s.catalog[code], decoded)
        agent.observe(belief, code, patient.has(code))
        top = agent.differential(belief, 1)[0]
        turns.append({'turn': turn, 'code': code, 'question': s.catalog[code], 'recorded': bool(decoded), 'reply': reply,
                      'reply_source': source, 'top_pathology': top['pathology'], 'top_probability': top['probability']})
        if top['probability'] >= stop_at:
            stopped = True
            break
    return {'patient': {'position': position, 'age': patient.age, 'sex': patient.sex,
                        'reason_for_consulting': s.decode(patient.initial)['question']},
            'policy': policy, 'turns': turns, 'stopped_at_confidence': stopped, 'differential': agent.differential(belief, 5),
            'evaluation_only': {'true_pathology': str(s.full_df['PATHOLOGY'].iat[row_idx])}, 'disclaimer': DISCLAIMER}


# ----------------------------------------------------------------------------- GraphQL API
def run_ask(s: Store, position: int, text: str, use_llm: bool) -> dict:
    with s.lock:
        s.ensure_loaded()
        if position >= len(s.test_idx):
            raise UserError(f'patientPosition must be below {len(s.test_idx)}.')
        patient = SyntheticPatient(s, int(s.test_idx[position]))
        matches = s.match_question(text.strip())
        if not matches:
            return {'matched': None, 'similarity': None, 'reply': 'I am not sure what you are asking; please rephrase.',
                    'other_candidates': [], 'recorded': False, 'reply_source': 'template', 'disclaimer': DISCLAIMER}
        code, question, similarity = matches[0]
        decoded = patient.answer(code)
        reply, source = verbalize_answer(get_llm(s) if use_llm else None, question, decoded)
        return {'matched': question, 'similarity': round(similarity, 2), 'recorded': bool(decoded), 'reply': reply, 'reply_source': source,
                'other_candidates': [q for _, q, _ in matches[1:]], 'disclaimer': DISCLAIMER}


def list_patients(s: Store, offset: int, limit: int) -> dict:
    s.ensure_loaded()
    rows = []
    for pos in range(offset, min(offset + limit, len(s.test_idx))):
        i = int(s.test_idx[pos])
        rows.append({'position': pos, 'age': int(s.full_df['AGE'].iat[i]), 'sex': str(s.full_df['SEX'].iat[i]),
                     'reason_for_consulting': s.decode(s.full_df['INITIAL_EVIDENCE'].iat[i])['question']})
    return {'total': len(s.test_idx), 'offset': offset, 'patients': rows}


def rebuild_llm(force: bool) -> dict:
    with STORE.lock:
        build_llm(force)
        STORE.llm = None
    return {'name': LLM_NAME, 'folder': str(settings.llm_dir), 'built': llm_built(), 'loaded': False}


def check_range(name: str, value: float, low: float, high: float) -> None:
    if not low <= value <= high:
        raise UserError(f'{name} must be between {low:g} and {high:g}.')


def format_cell(v: Any) -> str | None:
    """Format a table cell on the server so every client shows identical text."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, bool):
        return 'Yes' if v else 'No'
    if isinstance(v, int):
        return f'{v:,}'
    if isinstance(v, float):
        text = f'{v:,.3f}'.rstrip('0').rstrip('.')
        return '0' if text in ('-0', '') else text
    return str(v)


@strawberry.type(description='A labelled headline figure.')
class Metric:
    label: str
    value: str


@strawberry.type(description='A table; cells are pre-formatted strings and the first column is the row header.')
class Table:
    name: str
    caption: str
    columns: list[str]
    numeric_columns: list[bool]
    rows: list[list[str | None]]


@strawberry.type(description='A PNG chart with a text alternative.')
class Chart:
    name: str
    title: str
    alt: str
    png_base64: str


@strawberry.type(description='The common result shape of every analysis.')
class AnalysisResult:
    id: str
    title: str
    disclaimer: str
    metrics: list[Metric]
    tables: list[Table]
    charts: list[Chart]
    notes: list[str]
    elapsed_seconds: float | None


@strawberry.type
class TestResults:
    q1: AnalysisResult
    q2: AnalysisResult
    q3: AnalysisResult
    q4: AnalysisResult


@strawberry.type
class AnswerItem:
    id: str
    question: str
    answer: str
    meaning: str


@strawberry.type
class Summary:
    title: str
    disclaimer: str
    answers: list[AnswerItem]
    agent_line: str
    recommendations: list[str]
    markdown: str


@strawberry.type
class FileStatus:
    name: str
    present: bool


@strawberry.type
class LlmStatus:
    name: str
    folder: str
    built: bool
    loaded: bool


@strawberry.type
class ServerStatus:
    data_dir: str
    files: list[FileStatus]
    data_loaded: bool
    computed: list[str]
    llm: LlmStatus
    downloads_allowed: bool
    disclaimer: str


@strawberry.type
class PatientListing:
    position: int
    age: int
    sex: str
    reason_for_consulting: str


@strawberry.type
class PatientPage:
    total: int
    offset: int
    patients: list[PatientListing]


@strawberry.type
class InterviewTurn:
    turn: int
    code: str
    question: str
    recorded: bool
    reply: str
    reply_source: str
    top_pathology: str
    top_probability: float


@strawberry.type
class DifferentialItem:
    pathology: str
    probability: float


@strawberry.type
class EvaluationOnly:
    true_pathology: str


@strawberry.type
class Interview:
    patient: PatientListing
    policy: str
    turns: list[InterviewTurn]
    stopped_at_confidence: bool
    differential: list[DifferentialItem]
    evaluation_only: EvaluationOnly
    disclaimer: str


@strawberry.type
class PatientAnswer:
    matched: str | None
    similarity: float | None
    recorded: bool
    reply: str
    reply_source: str
    other_candidates: list[str]
    disclaimer: str


@strawberry.enum
class TestQuestion(Enum):
    Q1 = 'q1'
    Q2 = 'q2'
    Q3 = 'q3'
    Q4 = 'q4'


@strawberry.enum
class Policy(Enum):
    INFO_GAIN = 'info_gain'
    FREQUENCY = 'frequency'
    RANDOM = 'random'


@strawberry.input
class InterviewInput:
    patient_position: int = 0
    max_questions: int = 8
    use_llm: bool = False
    policy: Policy = Policy.INFO_GAIN
    stop_at: float = 0.9


@strawberry.input
class AskInput:
    text: str
    patient_position: int = 0
    use_llm: bool = False


def to_table(t: dict) -> Table:
    rows, width = t['rows'], len(t['columns'])
    numeric = []
    for i in range(width):
        cells = [r[i] for r in rows if r[i] is not None]
        numeric.append(bool(cells) and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in cells))
    return Table(name=t['name'], caption=t['caption'], columns=list(t['columns']), numeric_columns=numeric,
                 rows=[[format_cell(v) for v in r] for r in rows])


def to_result(d: dict) -> AnalysisResult:
    return AnalysisResult(
        id=d['id'], title=d['title'], disclaimer=d['disclaimer'], metrics=[Metric(label=m['label'], value=str(m['value'])) for m in d['metrics']],
        tables=[to_table(t) for t in d['tables']],
        charts=[Chart(name=c['name'], title=c['title'], alt=c['alt'], png_base64=c['png_base64']) for c in d['charts']],
        notes=list(d['notes']), elapsed_seconds=d.get('elapsed_seconds'))


def to_llm_status(d: dict) -> LlmStatus:
    return LlmStatus(name=d['name'], folder=d['folder'], built=d['built'], loaded=d['loaded'])


def to_interview(d: dict) -> Interview:
    p = d['patient']
    return Interview(
        patient=PatientListing(position=p['position'], age=p['age'], sex=p['sex'], reason_for_consulting=p['reason_for_consulting']),
        policy=d['policy'], stopped_at_confidence=d['stopped_at_confidence'], disclaimer=d['disclaimer'],
        turns=[InterviewTurn(**t) for t in d['turns']],
        differential=[DifferentialItem(pathology=x['pathology'], probability=x['probability']) for x in d['differential']],
        evaluation_only=EvaluationOnly(true_pathology=d['evaluation_only']['true_pathology']))


async def offload(fn: Callable, *args: Any) -> Any:
    """Run blocking pandas/sklearn/torch work off the event loop so the server stays responsive."""
    return await asyncio.to_thread(fn, *args)


@strawberry.type
class Query:
    @strawberry.field(description='Server, data-file and LLM state. Cheap; safe to poll.')
    def status(self) -> ServerStatus:
        d = settings.data_dir
        return ServerStatus(
            data_dir=str(d), files=[FileStatus(name=n, present=(d / n).exists()) for n in REQUIRED_FILES + [FULL_FILE]],
            data_loaded=STORE.loaded, computed=sorted(STORE.cache),
            llm=LlmStatus(name=LLM_NAME, folder=str(settings.llm_dir), built=llm_built(), loaded=STORE.llm is not None),
            downloads_allowed=settings.allow_download, disclaimer=DISCLAIMER)

    @strawberry.field(description='Section 12.1 data audit.')
    async def audit(self, refresh: bool = False) -> AnalysisResult:
        return to_result(await offload(STORE.cached, 'audit', compute_audit, refresh))

    @strawberry.field(description='Business questions Q1 to Q4 with their statistical tests.')
    async def tests(self, refresh: bool = False) -> TestResults:
        r = await offload(STORE.cached, 'tests', compute_tests, refresh)
        return TestResults(**{q: to_result(r[q]) for q in ('q1', 'q2', 'q3', 'q4')})

    @strawberry.field(description='One of the business-question analyses.')
    async def test(self, question: TestQuestion, refresh: bool = False) -> AnalysisResult:
        r = await offload(STORE.cached, 'tests', compute_tests, refresh)
        return to_result(r[question.value])

    @strawberry.field(description='Prediction models evaluated on the held-out split.')
    async def models(self, refresh: bool = False) -> AnalysisResult:
        return to_result(await offload(STORE.cached, 'models', compute_models, refresh))

    @strawberry.field(description='Simulated-patient evaluation of the question agent (n between 100 and 3000).')
    async def agent_evaluation(self, n: int = 1000, refresh: bool = False) -> AnalysisResult:
        check_range('n', n, 100, 3000)
        return to_result(await offload(STORE.cached, f'agent:{n}', lambda st: compute_agent_eval(st, n), refresh))

    @strawberry.field(description='Browse held-out synthetic patients (limit 1 to 100).')
    async def agent_patients(self, offset: int = 0, limit: int = 20) -> PatientPage:
        check_range('offset', offset, 0, 10 ** 9)
        check_range('limit', limit, 1, 100)
        d = await offload(list_patients, STORE, offset, limit)
        return PatientPage(total=d['total'], offset=d['offset'], patients=[PatientListing(**p) for p in d['patients']])

    @strawberry.field(description='Run a simulated interview with one held-out patient.')
    async def interview(self, input: InterviewInput) -> Interview:
        check_range('maxQuestions', input.max_questions, 1, 30)
        check_range('stopAt', input.stop_at, 0.5, 1.0)
        check_range('patientPosition', input.patient_position, 0, 10 ** 9)

        def work() -> dict:
            with STORE.lock:
                return run_interview(STORE, input.patient_position, input.max_questions, input.use_llm, input.policy.value, input.stop_at)
        return to_interview(await offload(work))

    @strawberry.field(description='Ask the simulated patient one free-text question.')
    async def ask_patient(self, input: AskInput) -> PatientAnswer:
        check_range('text length', len(input.text.strip()), 2, 300)
        check_range('patientPosition', input.patient_position, 0, 10 ** 9)
        d = await offload(run_ask, STORE, input.patient_position, input.text, input.use_llm)
        return PatientAnswer(**d)

    @strawberry.field(description='State of the local LLM saved next to this file.')
    def llm_status(self) -> LlmStatus:
        return LlmStatus(name=LLM_NAME, folder=str(settings.llm_dir), built=llm_built(), loaded=STORE.llm is not None)

    @strawberry.field(description='Whether the LLM phrases recorded answers faithfully (nPatients between 5 and 100).')
    async def llm_reliability(self, n_patients: int = 30, refresh: bool = False) -> AnalysisResult:
        check_range('nPatients', n_patients, 5, 100)
        return to_result(await offload(STORE.cached, f'llm_reliability:{n_patients}',
                                       lambda st: compute_llm_reliability(st, n_patients), refresh))

    @strawberry.field(description='Answers to the key business questions.')
    async def summary(self, refresh: bool = False) -> Summary:
        d = await offload(STORE.cached, 'summary', compute_summary, refresh)
        return Summary(title=d['title'], disclaimer=d['disclaimer'], agent_line=d['agent_line'], recommendations=list(d['recommendations']),
                       markdown=d['markdown'], answers=[AnswerItem(id=str(a['id']), question=a['question'], answer=a['answer'], meaning=a['meaning'])
                                                       for a in d['answers']])

    @strawberry.field(description='The presentation deck as Markdown text.')
    async def deck(self) -> str:
        return (await offload(STORE.cached, 'summary', compute_summary))['deck_markdown']


@strawberry.type
class Mutation:
    @strawberry.mutation(description='Download and save the local LLM (a few hundred MB, one-off).')
    async def build_llm(self, force: bool = False) -> LlmStatus:
        return to_llm_status(await offload(rebuild_llm, force))


schema = strawberry.Schema(
    query=Query, mutation=Mutation,
    extensions=[lambda: QueryDepthLimiter(max_depth=8),
                lambda: MaskErrors(should_mask_error=lambda e: e.original_error is not None and not isinstance(e.original_error, UserError),
                                   error_message='Unexpected server error.')])


def create_app() -> FastAPI:
    app = FastAPI(title='DDXPlus capstone GraphQL API', version='2.0.0', description=DISCLAIMER, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=['GET', 'POST'], allow_headers=['Content-Type'])
    app.include_router(GraphQLRouter(schema, graphql_ide='graphiql' if settings.enable_ide else None, allow_queries_via_get=False), prefix='/graphql')

    dist = settings.data_dir / 'dashboard' / 'dist'
    if dist.is_dir():
        app.mount('/', StaticFiles(directory=dist, html=True), name='dashboard')
    else:
        @app.get('/', response_class=HTMLResponse, include_in_schema=False)
        def landing() -> str:
            ide = '<li><a href="/graphql">GraphQL endpoint and GraphiQL explorer</a></li>' if settings.enable_ide else '<li>GraphQL endpoint: POST /graphql</li>'
            return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
                    '<title>DDXPlus capstone API</title></head><body><main><h1>DDXPlus capstone API</h1>'
                    f'<p>This server exposes a GraphQL API. The dashboard is not built yet (no dashboard/dist folder).</p><ul>{ide}'
                    '<li><a href="/report">Latest self-test report</a> (run <code>python capstone_api.py test</code> to create it)</li></ul>'
                    f'<p>{DISCLAIMER}</p></main></body></html>')

        @app.get('/report', include_in_schema=False)
        def report() -> FileResponse:
            reports = sorted(settings.out_dir.glob('selftest_report*.html'), key=lambda p: p.stat().st_mtime)
            if not reports:
                raise HTTPException(404, 'No self-test report yet; run: python capstone_api.py test')
            return FileResponse(reports[-1], media_type='text/html')

        @app.get('/favicon.ico', include_in_schema=False)
        def favicon() -> Response:
            return Response(status_code=204)
    return app


app = create_app()


# ----------------------------------------------------------------------------- command line
def print_payload(payload: dict) -> None:
    print(f'\n=== {payload["title"]} ===')
    for m in payload.get('metrics', []):
        print(f'  {m["label"]}: {m["value"]}')
    for t in payload.get('tables', []):
        print(f'\n  {t["caption"]}')
        print(pd.DataFrame(t['rows'], columns=t['columns']).to_string(index=False))
    for c in payload.get('charts', []):
        print(f'\n  Chart saved: {settings.out_dir / (c["name"] + ".png")}\n    {c["alt"]}')
    for note in payload.get('notes', []):
        print(f'  - {note}')


def run_command(what: str) -> None:
    jobs = {'audit': [lambda: STORE.cached('audit', compute_audit)],
            'tests': [lambda q=q: STORE.cached('tests', compute_tests)[q] for q in ['q1', 'q2', 'q3', 'q4']],
            'models': [lambda: STORE.cached('models', compute_models)],
            'agent': [lambda: STORE.cached('agent:1000', lambda st: compute_agent_eval(st, 1000))],
            'llm-reliability': [lambda: STORE.cached('llm_reliability:30', lambda st: compute_llm_reliability(st, 30))]}
    names = list(jobs) if what == 'all' else ([what] if what in jobs else [])
    for name in names:
        if name == 'llm-reliability' and what == 'all' and not llm_built():
            print('\nSkipping llm-reliability: the LLM is not built (use the buildLlm mutation or the dashboard).')
            continue
        for job in jobs[name]:
            print_payload(job())
    if what in ('summary', 'all'):
        result = STORE.cached('summary', compute_summary)
        print('\n' + result['markdown'])
        print(f'Files written to {settings.out_dir}')


# ----------------------------------------------------------------------------- self-test
RESULT_FIELDS = ('id title disclaimer elapsedSeconds metrics { label value } '
                 'tables { name caption columns numericColumns rows } charts { name title alt pngBase64 } notes')
INTERVIEW_QUERY = '''query($i: InterviewInput!) { interview(input: $i) { patient { position age sex reasonForConsulting } policy
    stoppedAtConfidence turns { turn question recorded reply replySource topPathology topProbability }
    differential { pathology probability } evaluationOnly { truePathology } } }'''
ASK_QUERY = 'query($i: AskInput!) { askPatient(input: $i) { matched similarity recorded reply replySource otherCandidates } }'
NUMBER = re.compile(r'[-+]?[\d,]*\.?\d+(e[-+]?\d+)?', re.I)
PAGE_STYLE = '''
:root{color-scheme:light dark;--bg:#fff;--fg:#1b1b1b;--muted:#4d4d4d;--line:#767676;--accent:#0b5cad;--head:#eef2f7}
@media (prefers-color-scheme:dark){:root{--bg:#121212;--fg:#f0f0f0;--muted:#c4c4c4;--line:#8a8a8a;--accent:#7db7ff;--head:#1f2a37}}
body{margin:0;background:var(--bg);color:var(--fg);font:1rem/1.5 system-ui,sans-serif}
header,nav,main{max-width:72rem;margin:0 auto;padding:.5rem 1rem}
h1{font-size:1.6rem}h2{font-size:1.3rem;margin-top:2rem;border-top:1px solid var(--line);padding-top:1rem}
a{color:var(--accent)}
.skip{position:absolute;left:-999px}.skip:focus{left:1rem;top:1rem;background:var(--bg);padding:.5rem;z-index:1}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
.scroll{overflow-x:auto;margin:.5rem 0 1rem}
table{border-collapse:collapse;min-width:100%}
caption{text-align:left;font-weight:600;padding:.25rem 0}
th,td{border:1px solid var(--line);padding:.3rem .6rem;text-align:left;vertical-align:top}
thead th{background:var(--head)}td.num{text-align:right;font-variant-numeric:tabular-nums}
dl{display:grid;grid-template-columns:max-content 1fr;gap:.2rem 1rem}dd{margin:0}
figure{margin:1rem 0}img{max-width:100%;height:auto}figcaption{color:var(--muted)}
'''


def print_table(columns: list[str], rows: list[list], limit: int = 25) -> None:
    df = pd.DataFrame([['' if v is None else v for v in r] for r in rows], columns=columns)
    print(df.head(limit).to_string(index=False))
    if len(df) > limit:
        print(f'  ... {len(df) - limit} more rows')


class Report:
    """Prints each section to the terminal and keeps it for an accessible, self-contained HTML page."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.body: list[str] = []
        self.sections: list[tuple[str, str]] = []
        self.figures: list[tuple[str, bytes]] = []

    def section(self, title: str) -> None:
        anchor = f'{self.prefix}{len(self.sections) + 1}'
        self.sections.append((anchor, title))
        self.body.append(f'<h2 id="{anchor}">{html.escape(title)}</h2>')
        print(f'\n=== {title} ===')

    def line(self, text: str) -> None:
        print(f'  {text}')
        self.body.append(f'<p>{html.escape(text)}</p>')

    def bullets(self, items: list[str]) -> None:
        for item in items:
            print(f'  - {item}')
        self.body.append('<ul>' + ''.join(f'<li>{html.escape(i)}</li>' for i in items) + '</ul>')

    def metrics(self, items: list[tuple[str, str]]) -> None:
        for label, value in items:
            print(f'  {label}: {value}')
        self.body.append('<dl>' + ''.join(f'<dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd>' for k, v in items) + '</dl>')

    def table(self, caption: str, columns: list[str], rows: list[list], numeric: list[bool] | None = None, limit: int = 25) -> None:
        print(f'\n  {caption}')
        print_table(columns, rows, limit)
        if numeric is None:
            numeric = []
            for i in range(len(columns)):
                cells = [r[i] for r in rows if r[i] not in (None, '')]
                numeric.append(bool(cells) and all(NUMBER.fullmatch(str(c)) for c in cells))
        head = ''.join(f'<th scope="col">{html.escape(str(c))}</th>' for c in columns)
        trs = []
        for r in rows[:500]:
            cells = []
            for i, v in enumerate(r):
                text = html.escape('' if v is None else str(v))
                cells.append(f'<th scope="row">{text}</th>' if i == 0 else (f'<td class="num">{text}</td>' if numeric[i] else f'<td>{text}</td>'))
            trs.append('<tr>' + ''.join(cells) + '</tr>')
        more = f'<p>{len(rows) - 500} more rows not shown.</p>' if len(rows) > 500 else ''
        label = html.escape(caption, quote=True)
        self.body.append(f'<div class="scroll" role="region" aria-label="{label}" tabindex="0"><table><caption>{html.escape(caption)}</caption>'
                         f'<thead><tr>{head}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>{more}')

    def chart(self, title: str, alt: str, png_base64: str) -> None:
        print(f'\n  Chart "{title}": {alt}')
        self.figures.append((title, base64.b64decode(png_base64)))
        self.body.append(f'<figure><img src="data:image/png;base64,{png_base64}" alt="{html.escape(alt, quote=True)}">'
                         f'<figcaption>{html.escape(title)}</figcaption></figure>')

    def result(self, r: dict) -> None:
        took = f' ({r["elapsedSeconds"]} s)' if r['elapsedSeconds'] is not None else ''
        self.section(f'{r["title"]}{took}')
        if r['metrics']:
            self.metrics([(m['label'], m['value']) for m in r['metrics']])
        for t in r['tables']:
            self.table(t['caption'], t['columns'], t['rows'], t['numericColumns'])
        for c in r['charts']:
            self.chart(c['title'], c['alt'], c['pngBase64'])
        if r['notes']:
            self.bullets(r['notes'])


def write_report(reports: list[Report], title: str) -> Path:
    nav = ''.join(f'<li><a href="#{a}">{html.escape(t)}</a></li>' for r in reports for a, t in r.sections)
    body = ''.join(part for r in reports for part in r.body)
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{html.escape(title)}</title><style>{PAGE_STYLE}</style></head><body>'
            '<a class="skip" href="#main">Skip to main content</a>'
            f'<header><h1>{html.escape(title)}</h1><p>{html.escape(DISCLAIMER)}</p></header>'
            f'<nav aria-label="Sections"><h2>Contents</h2><ul>{nav}</ul></nav><main id="main">{body}</main></body></html>')
    settings.out_dir.mkdir(exist_ok=True)
    path = settings.out_dir / 'selftest_report.html'
    try:
        path.write_text(page, encoding='utf-8')
    except PermissionError:  # the previous report is open in an editor or browser that locks it
        path = settings.out_dir / f'selftest_report_{time.strftime("%Y%m%d_%H%M%S")}.html'
        path.write_text(page, encoding='utf-8')
    return path


def show_figures(figures: list) -> None:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.image import imread
    if not figures:
        return
    if matplotlib.get_backend().lower() == 'agg':
        print(f'\nNo display available for matplotlib; the {len(figures)} charts are saved in {settings.out_dir}.')
        return
    for title, data in figures:
        fig = plt.figure(figsize=(9, 6), layout='constrained')
        ax = fig.add_subplot()
        ax.imshow(imread(io.BytesIO(data), format='png'))
        ax.axis('off')
        ax.set_title(title)
        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title(title)
    print(f'\nShowing {len(figures)} charts; close the windows to finish.')
    plt.show()


def show_interview(rep: Report, iv: dict, label: str, full: bool) -> None:
    p = iv['patient']
    top = iv['differential'][0]
    summary = f'{label}: {len(iv["turns"])} questions; leading: {top["pathology"]} ({top["probability"]:.2f}); true: {iv["evaluationOnly"]["truePathology"]}'
    if full:
        rep.line(f'Patient {p["position"]}: {p["age"]} y, {p["sex"]}; reason for consulting: {p["reasonForConsulting"]}')
        rep.table(f'Simulated interview ({label})', ['turn', 'question', 'patient reply', 'source', 'leading pathology', 'probability'],
                  [[t['turn'], t['question'], t['reply'], t['replySource'], t['topPathology'], round(t['topProbability'], 3)] for t in iv['turns']])
    rep.line(summary)


def selftest(agent_n: int = 200, llm_patients: int = 10, show: str = 'browser', build_llm_first: bool = False) -> int:
    """Run every GraphQL operation in-process (no server), print tables, write an HTML report; return 0 when nothing failed."""
    logging.getLogger('strawberry').setLevel(logging.CRITICAL)  # the validation checks below fail on purpose
    rep = Report('r')
    log: list[tuple[str, str, float, str]] = []

    def call(label: str, query: str, variables: dict | None = None, expect_error: str | None = None) -> dict | None:
        started = time.time()
        res = asyncio.run(schema.execute(query.replace('RESULT', RESULT_FIELDS), variable_values=variables))
        took = time.time() - started
        messages = [e.message for e in res.errors or []]
        if expect_error is not None:
            ok = any(expect_error in m for m in messages)
            detail = f'rejected: {messages[0]}' if ok else f'expected an error containing {expect_error!r}, got {messages or res.data}'
        else:
            ok = not messages
            detail = 'ok' if ok else '; '.join(messages)
        log.append((label, 'PASS' if ok else 'FAIL', took, detail))
        print(f'\n[{"PASS" if ok else "FAIL"}] {label} ({took:.1f} s)' + ('' if ok and expect_error is None else f' - {detail}'))
        return res.data if ok and expect_error is None else None

    d = call('status', '{ status { dataDir dataLoaded computed downloadsAllowed files { name present } llm { name folder built loaded } } }')
    if d:
        s = d['status']
        rep.section('Server and data status')
        rep.table('Data files', ['file', 'present'], [[f['name'], 'Yes' if f['present'] else 'No'] for f in s['files']])
        rep.line(f'LLM {s["llm"]["name"]}: built={s["llm"]["built"]}, folder={s["llm"]["folder"]}')

    d = call('audit', '{ audit { RESULT } }')
    if d:
        rep.result(d['audit'])

    d = call('tests (Q1 to Q4)', '{ tests { q1 { RESULT } q2 { RESULT } q3 { RESULT } q4 { RESULT } } }')
    if d:
        for q in ('q1', 'q2', 'q3', 'q4'):
            rep.result(d['tests'][q])
    for q in ('Q1', 'Q2', 'Q3', 'Q4'):
        call(f'test {q}', 'query($q: TestQuestion!) { test(question: $q) { id title } }', {'q': q})

    d = call('models', '{ models { RESULT } }')
    if d:
        rep.result(d['models'])

    d = call(f'agentEvaluation (n={agent_n})', 'query($n: Int!) { agentEvaluation(n: $n) { RESULT } }', {'n': agent_n})
    if d:
        rep.result(d['agentEvaluation'])

    d = call('agentPatients', '{ agentPatients(offset: 0, limit: 5) { total patients { position age sex reasonForConsulting } } }')
    if d:
        page = d['agentPatients']
        rep.section('Held-out synthetic patients')
        rep.table(f'First five of {page["total"]:,} patients', ['position', 'age', 'sex', 'reason for consulting'],
                  [[p['position'], p['age'], p['sex'], p['reasonForConsulting']] for p in page['patients']])

    rep.section('Simulated interviews (no LLM)')
    for policy in ('INFO_GAIN', 'FREQUENCY', 'RANDOM'):
        d = call(f'interview ({policy.lower()}, no LLM)', INTERVIEW_QUERY,
                 {'i': {'patientPosition': 0, 'maxQuestions': 6, 'useLlm': False, 'policy': policy, 'stopAt': 0.9}})
        if d:
            show_interview(rep, d['interview'], policy.lower(), full=policy == 'INFO_GAIN')

    rep.section('Asking the simulated patient (no LLM)')
    for text in ('Do you have a fever?', 'Do you have a cough?', 'qzx wvb'):
        d = call(f'askPatient "{text}"', ASK_QUERY, {'i': {'text': text, 'patientPosition': 0}})
        if d:
            a = d['askPatient']
            rep.line(f'"{text}" matched "{a["matched"]}" (similarity {a["similarity"]}); patient: {a["reply"]} [{a["replySource"]}]')

    d = call('llmStatus', '{ llmStatus { name folder built loaded } }')
    built = bool(d and d['llmStatus']['built'])
    if not built and build_llm_first:
        d = call('buildLlm', 'mutation { buildLlm { name built } }')
        built = bool(d and d['buildLlm']['built'])
    rep.section('Local LLM')
    if built:
        rep.line('The LLM is built; it only rephrases recorded answers and never adds clinical facts.')
        d = call('interview (info_gain, with LLM)', INTERVIEW_QUERY,
                 {'i': {'patientPosition': 0, 'maxQuestions': 3, 'useLlm': True, 'policy': 'INFO_GAIN', 'stopAt': 0.9}})
        if d:
            show_interview(rep, d['interview'], 'info_gain with LLM', full=True)
        d = call('askPatient (with LLM)', ASK_QUERY, {'i': {'text': 'Do you have a cough?', 'patientPosition': 0, 'useLlm': True}})
        if d:
            a = d['askPatient']
            rep.line(f'Matched "{a["matched"]}"; patient: {a["reply"]} [{a["replySource"]}]')
        d = call(f'llmReliability (nPatients={llm_patients})', 'query($n: Int!) { llmReliability(nPatients: $n) { RESULT } }', {'n': llm_patients})
        if d:
            rep.result(d['llmReliability'])
    else:
        rep.line('Skipped: the LLM is not built (rerun with --build-llm to download it).')
        log.append(('LLM operations', 'SKIP', 0.0, 'LLM not built'))

    d = call('summary', '{ summary { title agentLine recommendations answers { id question answer meaning } } }')
    if d:
        sm = d['summary']
        rep.section(sm['title'])
        rep.table('Answers to the business questions', ['id', 'question', 'answer'], [[a['id'], a['question'], a['answer']] for a in sm['answers']])
        rep.line(sm['agentLine'])
        rep.bullets(list(sm['recommendations']))
    d = call('deck', '{ deck }')
    if d:
        rep.line(f'The presentation deck has {len(d["deck"].splitlines())} lines of Markdown.')

    call('validation: agentEvaluation n=5', 'query { agentEvaluation(n: 5) { title } }', expect_error='between')
    call('validation: interview maxQuestions=99', INTERVIEW_QUERY, {'i': {'maxQuestions': 99}}, expect_error='between')
    call('validation: askPatient position out of range', ASK_QUERY, {'i': {'text': 'fever', 'patientPosition': 10 ** 8}}, expect_error='below')
    call('validation: unknown field', '{ nonsense }', expect_error='nonsense')

    end = Report('s')
    end.section('Self-test summary')
    end.table('Step results', ['step', 'result', 'seconds', 'detail'], [[name, res, f'{secs:.1f}', detail[:90]] for name, res, secs, detail in log],
              limit=len(log))
    passed = sum(res == 'PASS' for _, res, _, _ in log)
    failed = sum(res == 'FAIL' for _, res, _, _ in log)
    end.line(f'{passed} passed, {failed} failed, {len(log) - passed - failed} skipped.')
    path = write_report([end, rep], 'DDXPlus capstone self-test')
    print(f'\nHTML report: {path}\nCharts saved in {settings.out_dir}.')
    if show == 'browser' and not webbrowser.open(path.as_uri()):
        print('Could not open a browser; open the report file above.')
    elif show == 'window':
        show_figures(rep.figures)
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=settings.data_dir, help='folder with the DDXPlus files')
    parser.add_argument('--no-download', action='store_true', help='never download validate.csv or the LLM')
    checks = argparse.ArgumentParser(add_help=False)
    checks.add_argument('--show', choices=['browser', 'window', 'none'], default='browser',
                        help='where to show the charts: the HTML report in a browser, matplotlib windows, or nowhere (tables always print)')
    checks.add_argument('--no-show', action='store_true', help='same as --show none')
    checks.add_argument('--agent-n', type=int, default=200, help='simulated patients for the agent evaluation (100 to 3000)')
    checks.add_argument('--llm-patients', type=int, default=10, help='patients for the LLM reliability check (5 to 100)')
    checks.add_argument('--build-llm', action='store_true', help='download and save the LLM first if it is missing')
    sub = parser.add_subparsers(dest='command')
    sub.add_parser('test', parents=[checks], help='run and check every GraphQL operation, showing tables and charts (default)')
    serve = sub.add_parser('serve', parents=[checks], help='start the API server')
    serve.add_argument('--host', default='127.0.0.1')
    serve.add_argument('--port', type=int, default=8000)
    serve.add_argument('--cors-origin', action='append', default=[], help='extra allowed browser origin (repeatable)')
    serve.add_argument('--no-ide', action='store_true', help='disable the GraphiQL explorer')
    serve.add_argument('--selftest', action='store_true', help='run every operation first (this also warms the cache), then serve')
    sub.add_parser('schema', help='print the GraphQL schema (SDL)')
    run = sub.add_parser('run', help='run an analysis and print its tables')
    run.add_argument('what', choices=['audit', 'tests', 'models', 'agent', 'llm-reliability', 'summary', 'all'])
    args = parser.parse_args()
    settings.data_dir = args.data_dir.resolve()
    settings.allow_download = not args.no_download
    if args.command == 'schema':
        print(schema.as_str())
        return
    if args.command == 'run':
        run_command(args.what)
        return

    def check() -> int:
        return selftest(getattr(args, 'agent_n', 200), getattr(args, 'llm_patients', 10),
                        'none' if getattr(args, 'no_show', False) else getattr(args, 'show', 'browser'), getattr(args, 'build_llm', False))

    if args.command in (None, 'test'):
        sys.exit(check())
    if args.selftest:
        try:
            if check():
                print('The self-test reported failures; serving anyway.')
        except Exception as err:
            print(f'The self-test stopped early ({type(err).__name__}: {err}); serving anyway.')
    import uvicorn
    settings.enable_ide = not args.no_ide
    settings.cors_origins += args.cors_origin
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == '__main__':
    main()
