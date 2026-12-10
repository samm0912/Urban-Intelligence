/* Shared Urban Intelligence Frontend Engine (Theme Switcher, White Maps, Client Cache & SPA Navigation) */

window.UI = {
  _apiCache: new Map(),
  _pendingGets: new Map(),
  _pageCache: new Map(),
  _activeMaps: [],

  getTheme() {
    return document.documentElement.getAttribute('data-theme') || 'dark';
  },

  applyTheme(theme) {
    const t = theme === 'light' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', t);
    localStorage.setItem('ui_theme', t);

    const lbl = document.getElementById('themeLabel');
    const icon = document.getElementById('themeIcon');
    if (lbl) lbl.textContent = t === 'dark' ? 'Light' : 'Dark';
    if (icon) {
      icon.setAttribute('data-lucide', t === 'dark' ? 'sun' : 'moon');
      if (window.lucide) window.lucide.createIcons();
    }
    this.rethemePlotlyCharts();
  },

  toggleTheme() {
    this.applyTheme(this.getTheme() === 'dark' ? 'light' : 'dark');
  },

  rethemePlotlyCharts() {
    if (!window.Plotly) return;
    const isLight = this.getTheme() === 'light';
    const textColor = isLight ? '#334155' : '#94a3b8';
    const titleColor = isLight ? '#0f172a' : '#f1f5f9';
    const legendColor = isLight ? '#1e293b' : '#cbd5e1';
    const plotBg = isLight ? 'rgba(241, 245, 249, 0.55)' : 'rgba(15, 23, 42, 0.35)';
    const gridColor = isLight ? 'rgba(15, 23, 42, 0.08)' : 'rgba(148, 163, 184, 0.1)';

    document.querySelectorAll('.js-plotly-plot').forEach((el) => {
      try {
        Plotly.relayout(el, {
          'title.font.color': titleColor,
          'font.color': textColor,
          'plot_bgcolor': plotBg,
          'legend.font.color': legendColor,
          'xaxis.gridcolor': gridColor,
          'yaxis.gridcolor': gridColor,
          'polar.bgcolor': plotBg,
          'polar.angularaxis.tickfont.color': legendColor,
        });
      } catch (e) {}
    });
  },

  getCity() {
    const sel = document.getElementById('globalCitySelect');
    return sel ? sel.value : 'bengaluru';
  },

  switchCity(newCity) {
    const url = new URL(window.location.href);
    url.searchParams.set('city', newCity);
    this.updateNavLinksCity(newCity);
    this.navigateTo(url.pathname + url.search);
  },

  updateNavLinksCity(cityId) {
    document.querySelectorAll('a.nav-link[data-nav-url]').forEach((a) => {
      a.setAttribute('href', `${a.dataset.navUrl}?city=${cityId}`);
    });
    const pdfBtn = document.getElementById('exportPdfBtn');
    if (pdfBtn) pdfBtn.setAttribute('href', `/api/report/pdf?city=${cityId}`);
  },

  async apiGet(path, ttlMs = 300000) {
    const now = Date.now();
    const cached = this._apiCache.get(path);
    if (cached && now - cached.ts < ttlMs) {
      return cached.data;
    }
    if (this._pendingGets.has(path)) {
      return this._pendingGets.get(path);
    }

    const req = fetch(path)
      .then((resp) => {
        if (!resp.ok) throw new Error(`API ${path} failed (${resp.status})`);
        return resp.json();
      })
      .then((data) => {
        this._apiCache.set(path, { ts: Date.now(), data });
        this._pendingGets.delete(path);
        return data;
      })
      .catch((err) => {
        this._pendingGets.delete(path);
        throw err;
      });

    this._pendingGets.set(path, req);
    return req;
  },

  async apiPost(path, body) {
    const resp = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      throw new Error(`API ${path} failed (${resp.status})`);
    }
    return resp.json();
  },

  plotlyLayout(title, extra = {}) {
    const isLight = this.getTheme() === 'light';
    return Object.assign({
      title: { text: title, font: { color: isLight ? '#0f172a' : '#f1f5f9', size: 14, family: 'Inter, sans-serif' }, x: 0.02 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: isLight ? 'rgba(241, 245, 249, 0.55)' : 'rgba(15, 23, 42, 0.35)',
      font: { color: isLight ? '#334155' : '#94a3b8', family: 'Inter, sans-serif', size: 11 },
      margin: { t: 44, r: 20, b: 44, l: 54 },
      xaxis: { gridcolor: isLight ? 'rgba(15,23,42,0.08)' : 'rgba(148,163,184,0.1)', zerolinecolor: 'rgba(148,163,184,0.15)' },
      yaxis: { gridcolor: isLight ? 'rgba(15,23,42,0.08)' : 'rgba(148,163,184,0.1)', zerolinecolor: 'rgba(148,163,184,0.15)' },
      legend: { orientation: 'h', y: -0.2, font: { color: isLight ? '#1e293b' : '#cbd5e1', size: 11 } },
      hovermode: 'closest',
    }, extra);
  },

  plotlyConfig: { responsive: true, displayModeBar: true, displaylogo: false },

  /* Maps always retain a crisp white/light geographical canvas in both Dark and Light themes */
  lightTiles() {
    return L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19,
    });
  },

  darkTiles() {
    return this.lightTiles();
  },

  addBaseLayers(map) {
    this._activeMaps.push(map);
    const streetOsm = this.lightTiles().addTo(map);
    const topoMap = L.tileLayer('https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenTopoMap contributors',
      maxZoom: 17,
    });
    const satellite = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
      attribution: 'Tiles &copy; Esri',
      maxZoom: 18,
    });
    L.control.layers({ 'Light Street Map': streetOsm, 'Topographic': topoMap, 'Satellite': satellite }, null, { position: 'topright' }).addTo(map);
    return streetOsm;
  },

  cleanupPreviousPage() {
    if (window.Plotly) {
      document.querySelectorAll('.js-plotly-plot').forEach((el) => {
        try { Plotly.purge(el); } catch (e) {}
      });
    }
    this._activeMaps.forEach((m) => {
      try { m.remove(); } catch (e) {}
    });
    this._activeMaps = [];
  },

  async navigateTo(targetUrl, pushState = true) {
    const bar = document.getElementById('navProgress');
    if (bar) {
      bar.classList.add('active');
      bar.style.width = '45%';
    }

    try {
      let htmlText = this._pageCache.get(targetUrl);
      if (!htmlText) {
        const resp = await fetch(targetUrl, { headers: { 'X-Requested-With': 'UrbanSPA' } });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        htmlText = await resp.text();
        this._pageCache.set(targetUrl, htmlText);
      }

      if (bar) bar.style.width = '80%';

      const doc = new DOMParser().parseFromString(htmlText, 'text/html');
      const newBody = doc.getElementById('mainPageBody');
      const newTitle = doc.getElementById('topbarTitle');
      const newMeta = doc.getElementById('topbarMeta');
      const newScripts = doc.getElementById('pageScriptsHost');

      if (!newBody) {
        window.location.href = targetUrl;
        return;
      }

      this.cleanupPreviousPage();

      const currentBody = document.getElementById('mainPageBody');
      currentBody.innerHTML = newBody.innerHTML;
      currentBody.style.animation = 'none';
      void currentBody.offsetWidth;
      currentBody.style.animation = '';

      if (newTitle) document.getElementById('topbarTitle').innerHTML = newTitle.innerHTML;
      if (newMeta) document.getElementById('topbarMeta').innerHTML = newMeta.innerHTML;
      if (doc.title) document.title = doc.title;

      // Update active sidebar tab highlight smoothly
      const parsedUrl = new URL(targetUrl, window.location.origin);
      document.querySelectorAll('a.nav-link[data-nav-url]').forEach((a) => {
        a.classList.toggle('active', a.dataset.navUrl === parsedUrl.pathname);
      });

      const cityParam = parsedUrl.searchParams.get('city');
      if (cityParam) {
        const sel = document.getElementById('globalCitySelect');
        if (sel) sel.value = cityParam;
        this.updateNavLinksCity(cityParam);
      }

      if (pushState) {
        history.pushState({ url: targetUrl }, '', targetUrl);
      }

      // Close mobile drawer if open
      const sidebar = document.getElementById('appSidebar');
      if (sidebar) sidebar.classList.remove('open');

      // Execute target page's inline scripts cleanly in isolated scope
      if (newScripts) {
        const host = document.getElementById('pageScriptsHost');
        host.innerHTML = '';
        newScripts.querySelectorAll('script').forEach((sc) => {
          const code = sc.textContent || '';
          if (code.trim()) {
            try {
              const fn = new Function(code);
              fn();
            } catch (err) {
              console.error('Page script execution error:', err);
            }
          }
        });
      }

      if (window.lucide) window.lucide.createIcons();
      window.scrollTo({ top: 0, behavior: 'instant' });
    } catch (err) {
      console.error('SPA navigation fallback:', err);
      window.location.href = targetUrl;
    } finally {
      if (bar) {
        bar.style.width = '100%';
        setTimeout(() => {
          bar.classList.remove('active');
          bar.style.width = '0%';
        }, 180);
      }
    }
  },

  setStatus(id, html) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = html;
  },

  exportCsv(filename, rows) {
    if (!rows || !rows.length) return;
    const keys = Object.keys(rows[0]);
    const csv = [keys.join(','), ...rows.map(r => keys.map(k => JSON.stringify(r[k] ?? '')).join(','))].join('\n');
    const blob = new Blob([csv], { type: 'text/csv' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
  }
};

document.addEventListener('DOMContentLoaded', () => {
  UI.applyTheme(UI.getTheme());
  if (window.lucide) window.lucide.createIcons();

  // Intercept sidebar links for instant zero-reload SPA tab switching
  document.addEventListener('click', (e) => {
    const link = e.target.closest('a.nav-link[data-nav-url]');
    if (!link) return;
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
    e.preventDefault();
    const href = link.getAttribute('href');
    if (href) UI.navigateTo(href);
  });

  window.addEventListener('popstate', () => {
    UI.navigateTo(window.location.pathname + window.location.search, false);
  });
});
