/* Shared Urban Intelligence Frontend Helpers (Plotly theme, API fetch, City switching) */

window.UI = {
  getCity() {
    const sel = document.getElementById('globalCitySelect');
    return sel ? sel.value : 'bengaluru';
  },

  switchCity(newCity) {
    const url = new URL(window.location.href);
    url.searchParams.set('city', newCity);
    window.location.href = url.toString();
  },

  async apiGet(path) {
    const resp = await fetch(path);
    if (!resp.ok) {
      throw new Error(`API ${path} failed (${resp.status})`);
    }
    return resp.json();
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
    return Object.assign({
      title: { text: title, font: { color: '#f1f5f9', size: 14, family: 'Inter, sans-serif' }, x: 0.02 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(15, 23, 42, 0.35)',
      font: { color: '#94a3b8', family: 'Inter, sans-serif', size: 11 },
      margin: { t: 44, r: 20, b: 44, l: 54 },
      xaxis: { gridcolor: 'rgba(148,163,184,0.1)', zerolinecolor: 'rgba(148,163,184,0.15)' },
      yaxis: { gridcolor: 'rgba(148,163,184,0.1)', zerolinecolor: 'rgba(148,163,184,0.15)' },
      legend: { orientation: 'h', y: -0.2, font: { color: '#cbd5e1', size: 11 } },
      hovermode: 'closest',
    }, extra);
  },

  plotlyConfig: { responsive: true, displayModeBar: true, displaylogo: false },

  darkTiles() {
    // OpenStreetMap standard tiles styled for dark command-center UI (zero API key required)
    return L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19,
      className: 'dark-osm-tiles',
    });
  },

  addBaseLayers(map) {
    const darkOsm = this.darkTiles().addTo(map);
    const streetOsm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19,
    });
    const satellite = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
      attribution: 'Tiles &copy; Esri',
      maxZoom: 18,
    });
    L.control.layers({ 'Dark Map': darkOsm, 'Street Map': streetOsm, 'Satellite': satellite }, null, { position: 'topright' }).addTo(map);
    return darkOsm;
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
  if (window.lucide) window.lucide.createIcons();
});
