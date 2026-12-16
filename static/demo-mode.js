// Online demo mode.
// When the dashboard is opened anywhere other than localhost, there is no Python
// server behind it. This file answers the dashboard's /api/ requests from a
// recorded session in /demo-data, replaying it in a loop. Running locally with
// `python main.py` is unchanged: this file does nothing on localhost.
(function () {
  if (['localhost', '127.0.0.1', '[::1]', ''].includes(location.hostname)) return;

  const realFetch = window.fetch.bind(window);
  let manifest = null;
  const started = Date.now();
  const cache = new Map();
  const AUTH_KEY = 'hearthDemoSignedIn';

  const loadJson = path => {
    if (!cache.has(path)) {
      cache.set(path, realFetch(path).then(r => {
        if (!r.ok) throw new Error('Demo data missing: ' + path);
        return r.json();
      }));
    }
    return cache.get(path);
  };
  const reply = (body, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
  const pad = n => String(n).padStart(3, '0');

  async function frameNo() {
    manifest = manifest || await loadJson('/demo-data/manifest.json');
    return Math.floor((Date.now() - started) / manifest.interval_ms) % manifest.frames;
  }

  const READ_ONLY = 'This online demo is read-only. Run Hearth AI on your computer to try this.';

  window.fetch = async function (input, init) {
    const url = new URL(typeof input === 'string' ? input : input.url, location.href);
    if (url.origin !== location.origin || !url.pathname.startsWith('/api/')) return realFetch(input, init);
    const name = url.pathname.slice(5);
    const method = ((init && init.method) || 'GET').toUpperCase();

    if (name === 'login') {
      sessionStorage.setItem(AUTH_KEY, '1');
      return reply({ message: 'Logged in', user: { username: 'admin', role: 'admin', display_name: null } });
    }
    if (name === 'logout') {
      sessionStorage.removeItem(AUTH_KEY);
      return reply({ message: 'Logged out' });
    }
    if (name === 'auth_status') {
      return reply(sessionStorage.getItem(AUTH_KEY)
        ? { logged_in: true, username: 'admin', display_name: null, role: 'admin', patients: [] }
        : { logged_in: false });
    }
    if (name === 'guardians') return reply([]);
    if (method !== 'GET') return reply({ error: READ_ONLY }, 403);

    const f = await frameNo();
    if (['overview', 'patients', 'live', 'alerts'].includes(name)) {
      const frame = await loadJson('/demo-data/f' + pad(f) + '.json');
      return reply(frame[name]);
    }
    const m = name.match(/^(patients|patient)\/(\d+)$/);
    if (m) {
      const key = f - (f % manifest.detail_every);
      const details = await loadJson('/demo-data/d' + pad(key) + '.json');
      const entry = details[m[2]];
      if (!entry) return reply({ found: false, error: 'Patient ' + m[2] + ' not found in session' }, 404);
      return reply(m[1] === 'patients' ? entry.detail : entry.search);
    }
    return reply({ error: 'Not available in the online demo' }, 404);
  };

  document.addEventListener('DOMContentLoaded', () => {
    const note = document.createElement('div');
    note.textContent = 'Online demo: replaying a recorded session of simulated patients';
    note.style.cssText = 'position:fixed;left:50%;bottom:14px;transform:translateX(-50%);z-index:9999;' +
      'padding:6px 14px;border-radius:999px;font:500 12px/1.4 system-ui,sans-serif;' +
      'background:rgba(20,20,28,.82);color:#fff;pointer-events:none;max-width:90vw;text-align:center';
    document.body.appendChild(note);
  });
})();
