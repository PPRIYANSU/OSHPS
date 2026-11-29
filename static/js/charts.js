/* Dashboard charts. Uses Chart.js when available (local vendor copy, then CDN);
   otherwise draws a simple accessible SVG bar chart so the dashboard still works offline. */
(function () {
  'use strict';
  const dataEl = document.getElementById('stats-data');
  if (!dataEl) return;
  const stats = JSON.parse(dataEl.textContent);
  const BLUE = '#1558b0', GREEN = '#17876a', AMBER = '#d49a1a';

  const defs = [
    { id: 'chart-modules', type: 'bar', labels: ['Diabetes', 'Heart disease'], values: [stats.diabetes, stats.heart], colors: [BLUE, GREEN] },
    { id: 'chart-risk', type: 'doughnut', labels: Object.keys(stats.risk), values: Object.values(stats.risk),
      colors: Object.keys(stats.risk).map((l) => (l.startsWith('Lower') ? GREEN : AMBER)) },  // colour by meaning, not by key order
    { id: 'chart-timeline', type: 'line', labels: stats.timeline.labels.map((d) => d.slice(5)), values: stats.timeline.values, colors: [BLUE] },
  ];

  function withChartJs() {
    defs.forEach((d) => {
      const dataset = { data: d.values, backgroundColor: d.type === 'line' ? 'rgba(21,88,176,.15)' : d.colors, borderColor: d.colors[0], borderWidth: d.type === 'line' ? 2 : 0, fill: d.type === 'line', tension: .3 };
      new Chart(document.getElementById(d.id), {
        type: d.type, data: { labels: d.labels, datasets: [dataset] },
        options: { responsive: true, maintainAspectRatio: false,
          plugins: { legend: { display: d.type === 'doughnut', position: 'bottom' } },
          scales: d.type === 'doughnut' ? {} : { y: { beginAtZero: true, ticks: { precision: 0 } } } },
      });
    });
  }

  function svgFallback() {
    defs.forEach((d) => {
      const canvas = document.getElementById(d.id); if (!canvas) return;
      const W = 320, H = 240, pad = 28, max = Math.max(1, ...d.values);
      const n = d.values.length, bw = (W - pad * 2) / n;
      let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${canvas.getAttribute('aria-label')}" xmlns="http://www.w3.org/2000/svg">`;
      svg += `<line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="#b9c9d9"/>`;
      d.values.forEach((v, i) => {
        const h = (H - pad * 2 - 14) * v / max, x = pad + i * bw + bw * .18, w = bw * .64;
        const color = d.colors[i % d.colors.length];
        svg += `<rect x="${x}" y="${H - pad - h}" width="${w}" height="${h}" rx="3" fill="${color}"/>`;
        svg += `<text x="${x + w / 2}" y="${H - pad - h - 4}" text-anchor="middle" font-size="11" fill="#0f2a43">${v}</text>`;
        if (n <= 4 || i % 3 === 0) svg += `<text x="${x + w / 2}" y="${H - 10}" text-anchor="middle" font-size="${n <= 4 ? 11 : 9}" fill="#52667a">${d.labels[i]}</text>`;
      });
      canvas.replaceWith(Object.assign(document.createElement('div'), { innerHTML: svg + '</svg>' }).firstChild);
    });
  }

  function load(urls) {
    if (window.Chart) return withChartJs();
    if (!urls.length) return svgFallback();
    const s = document.createElement('script');
    s.src = urls[0];
    s.onload = () => (window.Chart ? withChartJs() : load(urls.slice(1)));
    s.onerror = () => load(urls.slice(1));
    document.head.appendChild(s);
  }
  // 1) local copy (offline labs)  2) pinned CDN copy  3) built-in SVG fallback
  load(['/static/js/vendor/chart.umd.min.js', 'https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js']);
})();
