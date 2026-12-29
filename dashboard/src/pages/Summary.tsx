import { api } from '../api';
import { AsyncView, Busy, DataTable, Page } from '../components';
import { useAction, useRemote } from '../hooks';

async function downloadDeck(): Promise<string> {
  const text = await api.deck();
  const url = URL.createObjectURL(new Blob([text], { type: 'text/markdown' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'capstone_deck.md';
  link.click();
  URL.revokeObjectURL(url);
  return 'The slide deck was saved as capstone_deck.md.';
}

export function SummaryPage() {
  const remote = useRemote((refresh, signal) => api.summary(refresh, signal), []);
  const deck = useAction(downloadDeck);
  return (
    <Page title="Summary" intro="The business questions in plain language, what to do next, and the slide deck as Markdown.">
      <AsyncView remote={remote} recompute>
        {(s) => (
          <>
            <section aria-labelledby="answers-heading">
              <h2 id="answers-heading">{s.title}</h2>
              <DataTable table={{
                name: 'answers', caption: 'Answers to the business questions', columns: ['No.', 'Question', 'Answer', 'What it means'],
                numericColumns: [false, false, false, false],
                rows: s.answers.map((a) => [a.id, a.question, a.answer, a.meaning]),
              }} />
              <p>{s.agentLine}</p>
            </section>
            <section aria-labelledby="next-heading">
              <h2 id="next-heading">Recommendations</h2>
              <ul>{s.recommendations.map((r) => <li key={r}>{r}</li>)}</ul>
            </section>
            <section aria-labelledby="deck-heading">
              <h2 id="deck-heading">Slide deck</h2>
              <button type="button" disabled={deck.loading} onClick={() => deck.run()}>Download the deck (Markdown)</button>
              <Busy loading={deck.loading} error={deck.error} label="Preparing the deck." />
              {deck.data && <p role="status">{deck.data}</p>}
            </section>
            <p class="muted">{s.disclaimer}</p>
          </>
        )}
      </AsyncView>
    </Page>
  );
}
