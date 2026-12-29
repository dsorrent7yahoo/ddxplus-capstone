import { useEffect, useRef, useState } from 'preact/hooks';
import { useHash } from './hooks';
import { navItems } from './nav';
import { routes } from './routes';

function focusTitle() {
  document.getElementById('page-title')?.focus();
}

export function App() {
  const hash = useHash();
  const [menuOpen, setMenuOpen] = useState(false);
  const item = navItems.find((i) => i.path === hash) ?? navItems[0];
  const Current = routes[item.path];
  const firstRender = useRef(true);

  useEffect(() => {
    document.title = `${item.label} - DDXPlus capstone dashboard`;
    setMenuOpen(false);
    if (firstRender.current) { firstRender.current = false; return undefined; }
    const timer = window.setTimeout(focusTitle, 50);
    return () => window.clearTimeout(timer);
  }, [item.path]);

  return (
    <>
      <a class="skip-link" href="#main" onClick={(e) => { e.preventDefault(); focusTitle(); }}>Skip to main content</a>
      <header class="site-header">
        <p class="brand">DDXPlus capstone dashboard</p>
        <button type="button" class="menu-toggle secondary" aria-expanded={menuOpen} aria-controls="site-nav" onClick={() => setMenuOpen(!menuOpen)}>
          Menu
        </button>
      </header>
      <div class="layout">
        <nav id="site-nav" aria-label="Main" class={menuOpen ? 'open' : undefined}>
          <ul>
            {navItems.map((i) => (
              <li key={i.path}>
                <a href={`#/${i.path}`} aria-current={i.path === item.path ? 'page' : undefined}>{i.label}</a>
              </li>
            ))}
          </ul>
        </nav>
        <main id="main">
          <Current />
        </main>
      </div>
      <footer class="site-footer">
        <p>Research only: the data are synthetic and nothing here is clinical advice.</p>
      </footer>
    </>
  );
}
