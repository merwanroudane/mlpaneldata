/* main.js — Load tables from extracted text files into the page */
document.addEventListener('DOMContentLoaded', function() {

  const tableMap = {
    'pretests-table':    'assets/tables/table_01.txt',
    'regression-table':  'assets/tables/table_10.txt',
    'summary-table':     'assets/tables/table_11.txt',
    'comparison-table':  'assets/tables/table_27.txt',
  };

  Object.entries(tableMap).forEach(([id, path]) => {
    const el = document.getElementById(id);
    if (!el) return;
    fetch(path)
      .then(r => r.ok ? r.text() : Promise.reject('Not found'))
      .then(text => { el.textContent = text; })
      .catch(() => { el.textContent = '(Table loading... view the notebook for full results)'; });
  });

  // Smooth scroll for anchor links
  document.querySelectorAll('a[href^="#"]').forEach(a => {
    a.addEventListener('click', e => {
      e.preventDefault();
      const target = document.querySelector(a.getAttribute('href'));
      if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  });
});
