import { useCallback, useEffect, useRef, useState } from 'preact/hooks';

export interface Remote<T> {
  data: T | undefined;
  error: string | undefined;
  loading: boolean;
  reload: (refresh?: boolean) => void;
}

const describe = (err: unknown) => (err instanceof Error ? err.message : String(err));

export function useRemote<T>(load: (refresh: boolean, signal: AbortSignal) => Promise<T>, deps: readonly unknown[]): Remote<T> {
  const [state, setState] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: true });
  const [tick, setTick] = useState({ n: 0, refresh: false });
  const loadRef = useRef(load);
  loadRef.current = load;

  useEffect(() => {
    const controller = new AbortController();
    setState((s) => ({ data: s.data, loading: true }));
    loadRef.current(tick.refresh, controller.signal).then(
      (data) => { if (!controller.signal.aborted) setState({ data, loading: false }); },
      (err) => { if (!controller.signal.aborted) setState((s) => ({ data: s.data, loading: false, error: describe(err) })); },
    );
    return () => controller.abort();
  }, [tick, ...deps]);

  const reload = useCallback((refresh = false) => setTick((t) => ({ n: t.n + 1, refresh })), []);
  return { data: state.data, error: state.error, loading: state.loading, reload };
}

export interface Action<A extends unknown[], T> {
  run: (...args: A) => void;
  data: T | undefined;
  error: string | undefined;
  loading: boolean;
}

export function useAction<A extends unknown[], T>(fn: (...args: A) => Promise<T>): Action<A, T> {
  const [state, setState] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: false });
  const run = useCallback((...args: A) => {
    setState((s) => ({ data: s.data, loading: true }));
    fn(...args).then(
      (data) => setState({ data, loading: false }),
      (err) => setState({ loading: false, error: describe(err) }),
    );
  }, [fn]);
  return { run, data: state.data, error: state.error, loading: state.loading };
}

export function useHash(): string {
  const read = () => window.location.hash.replace(/^#\/?/, '') || 'overview';
  const [hash, setHash] = useState(read);
  useEffect(() => {
    const onChange = () => setHash(read());
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return hash;
}
