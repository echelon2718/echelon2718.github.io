(() => {
  const theme = document.querySelector('#reading-theme');
  if (!theme) return;
  const root = document.documentElement;
  const english = root.lang.startsWith('en');
  const update = () => {
    const dark = root.dataset.bsTheme === 'dark';
    theme.setAttribute('aria-pressed', String(dark));
    theme.title = english ? (dark ? 'Use light mode' : 'Use dark mode') : (dark ? 'Mode terang' : 'Mode gelap');
    document.querySelectorAll('#mode-toggle + ul button').forEach(button => {
      const selected = Theme.isSystemTheme ? 'system' : root.dataset.bsTheme;
      button.classList.toggle('active',button.dataset.themeMode===selected);
    });
  };
  theme.onclick = () => Theme.update(root.dataset.bsTheme === 'dark' ? 'light' : 'dark');
  new MutationObserver(update).observe(root,{attributes:true,attributeFilter:['data-bs-theme','data-theme-persisted']});
  update();
  try {
    const path = location.pathname;
    // Honor explicit article links. Only the bare homepage recalls the chosen language.
    if (path === '/' && localStorage.getItem('notes-language') === 'en') {
      location.replace('/en/'+location.search+location.hash);
    }
    document.querySelectorAll('.languages a').forEach(link => {
      link.addEventListener('click', () => localStorage.setItem('notes-language', link.lang));
    });
    if (path !== '/' && !english) {
      document.querySelectorAll('a[href="/"]').forEach(a=>a.addEventListener('click',()=>localStorage.setItem('notes-language','id')));
    }
  } catch (_) {}
})();
