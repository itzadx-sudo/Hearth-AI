const esc = s => String(s ?? '').replace(/[&<>"']/g, c => (
  {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]
));

// Application state
let PTS = [], ALS = [], aFilt = 'all', sQ = '', IS_LIVE = false;
let RISK_THRESHOLD = 0.55;
let vCh = null, dCh = null, tsCh = null, patientTrendChart = null;
let currentRole = null, currentUserDisp = null, isSignup = false, openModalPid = null;
let _ov_pred_map = {};
let _gUsers = [];
let _ptPage = 0, _alPage = 0;
let _modalVitalsRange = 'all', _modalVitalsHist = [];
let _logoutCtrl = null, _adminBusy = false, _pollBusy = false;

const PT_PER_PAGE = 15;
const AL_PER_PAGE = 20;
const PAGE_TITLES = {
  patients: 'Patients',
  live: 'Live Monitor',
  alerts: 'Alerts',
  system: 'System',
};

function _isHighRisk(score, label) {
  if (label === 'HIGH RISK') return true;
  return score != null && score >= RISK_THRESHOLD;
}

function _riskClass(score, label) {
  if (_isHighRisk(score, label)) return 'hi';
  return (score || 0) >= 0.2 ? 'med' : 'lo';
}

function _riskChipClass(score, label) {
  if (_isHighRisk(score, label)) return 'cc_';
  return (score || 0) >= 0.2 ? 'cw_' : 'co_';
}

function _statusChipClass(st) {
  return st === 'Critical' ? 'cc_' : st === 'Unhealthy' ? 'cw_' : st === 'Healthy' ? 'co_' : 'cn_';
}

function _statusOf(p) {
  return p.status || p.worst_status || 'Unknown';
}

// Navigation switching
function go(page) {
  document.querySelectorAll('.page').forEach(x => {
    x.classList.remove('active');
    x.classList.remove('page-transition');
  });
  document.querySelectorAll('.nav-link').forEach(x => x.classList.remove('active'));
  const pg = document.getElementById('page-' + page);
  pg.classList.add('active');
  requestAnimationFrame(() => pg.classList.add('page-transition'));
  document.querySelector('[data-page="' + page + '"]').classList.add('active');
  document.getElementById('pg-title').textContent =
    page === 'overview' ? 'Hello, ' + (currentUserDisp || 'Admin') : (PAGE_TITLES[page] || page);
  if (page === 'overview') loadOv();
  if (page === 'patients') loadPts();
  if (page === 'live') loadLive();
  if (page === 'alerts') loadAlerts(true);
}

// Fetch JSON helper
function ft(url) {
  return fetch(url).then(r => {
    if (!r.ok) throw new Error(String(r.status));
    return r.json();
  });
}

// Counter animation synchronized with .ring-fill CSS transition
const _ringEase = (function () {
  const p1x = .16, p1y = 1, p2x = .3, p2y = 1;
  const cx = 3 * p1x, bx = 3 * (p2x - p1x) - cx, ax = 1 - cx - bx;
  const cy = 3 * p1y, by_ = 3 * (p2y - p1y) - cy, ay = 1 - cy - by_;
  const sx = t => ((ax * t + bx) * t + cx) * t;
  const sy = t => ((ay * t + by_) * t + cy) * t;
  const dsx = t => (3 * ax * t + 2 * bx) * t + cx;
  return x => {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let t = x;
    for (let i = 0; i < 8; i++) {
      const v = sx(t) - x;
      if (Math.abs(v) < 1e-5) return sy(t);
      const d = dsx(t);
      if (Math.abs(d) < 1e-6) break;
      t -= v / d;
    }
    return sy(t);
  };
})();

function cnt(id, n, dur = 600, ease = _ringEase) {
  const el = document.getElementById(id);
  if (!el) return;
  const end = parseInt(n, 10) || 0, prev = parseInt(el.textContent, 10) || 0;
  if (prev === end) { el.textContent = end; return; }
  let s = 0;
  const step = ts => {
    if (!s) s = ts;
    const p = Math.min((ts - s) / dur, 1);
    el.textContent = Math.round(prev + (end - prev) * ease(p));
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function _tc(s) {
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

// Ring chart math
const CIRC = 2 * Math.PI * 32;
function setRing(id, val, total, severity) {
  const el = document.getElementById(id);
  if (!el) return;
  const numEl = document.getElementById(id.replace('ring-', 'ring-num-'));
  const pctEl = document.getElementById(id.replace('ring-', 'ring-pct-'));
  const pct = total > 0 ? val / total : 0;
  if (numEl) cnt(numEl.id, val);
  if (pctEl) pctEl.textContent = total > 0 ? (pct * 100).toFixed(1) + '%' : '';
  el.style.strokeDashoffset = CIRC * (1 - pct);
  const color = severity === 'critical' ? 'var(--rose)'
    : severity === 'watch' ? 'var(--amber)' : 'var(--teal)';
  el.style.stroke = color;
  if (numEl) numEl.style.color = color;
}

// Toast popup
let _toastTimer = null;
function showToast(msg) {
  let t = document.getElementById('app-toast');
  if (!t) {
    t = document.createElement('div');
    t.id = 'app-toast';
    t.className = 'toast';
    t.innerHTML = '<div class="toast-icon"><svg width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg></div><span></span>';
    document.body.appendChild(t);
  }
  t.querySelector('span').textContent = msg;
  clearTimeout(_toastTimer);
  requestAnimationFrame(() => {
    t.classList.add('show');
    _toastTimer = setTimeout(() => t.classList.remove('show'), 3500);
  });
}

// Overview loader
async function loadOv() {
  try {
    const d = await ft('/api/overview');
    if (typeof d.risk_threshold === 'number') RISK_THRESHOLD = d.risk_threshold;
    IS_LIVE = d.live_mode === true;
    if (d.patients && d.patients.length) PTS = d.patients;
    _ov_pred_map = {};
    (d.leaderboard || []).forEach(r => {
      if (r.risk_score != null && r.risk_label && r.risk_label !== '—') _ov_pred_map[r.patient_id] = r;
    });
    (d.patients || []).forEach(p => {
      if (p.risk_score != null && p.risk_label && p.risk_label !== '—') _ov_pred_map[p.patient_id] = p;
    });
    drawStats(d);
    drawCharts(d);
    drawLb(d.leaderboard || []);
    drawAlertPrev(d.recent_alerts || []);
    _patchPtTableRiskScores();
    await _syncOpenModalFromOverview(d);
  } catch (e) {
    if (e.message !== 'training') console.error('ov', e);
  }
}

function _patchPtTableRiskScores() {
  const tb = document.getElementById('pt-tbody');
  if (!tb) return;
  tb.querySelectorAll('tr[data-pid]').forEach(row => {
    const pid = parseInt(row.dataset.pid, 10);
    const src = _ov_pred_map[pid];
    if (!src || src.risk_score == null) return;
    const sc = src.risk_score;
    const cls = _riskClass(sc, src.risk_label);
    const rb = row.querySelector('.rb');
    if (rb) rb.className = 'rb ' + cls;
    const rf = row.querySelector('.rf');
    if (rf) { rf.classList.remove('pending'); rf.style.width = sc * 100 + '%'; }
    const rv = row.querySelector('.rv');
    if (rv) { rv.style.opacity = '1'; rv.textContent = (sc * 100).toFixed(0) + '%'; }
    const chip = row.querySelector('.chip');
    let st = src.status || src.worst_status;
    if (!st || st === 'Unknown') st = _isHighRisk(sc, src.risk_label) ? 'Critical' : 'Healthy';
    if (chip) { chip.className = 'chip ' + _statusChipClass(st); chip.textContent = st; }
  });
}

async function _syncOpenModalFromOverview(d) {
  if (openModalPid === null) return;
  if (IS_LIVE) {
    try {
      const r = await ft('/api/patient/' + openModalPid);
      if (r.found) renderLivePatientModal(r.patient, r.session_id);
    } catch {}
    return;
  }
  const lb = (d.leaderboard || []).find(r => r.patient_id === openModalPid);
  const pt = (d.patients || []).find(p => p.patient_id === openModalPid);
  const body = document.getElementById('m-body');
  if (!body) return;
  const src = lb || pt;
  if (src && src.risk_score != null) {
    const sc = src.risk_score;
    const rCol = riskColor(sc);
    const riskChip = body.querySelector('.modal-risk-chip');
    if (riskChip) {
      riskChip.className = 'chip modal-risk-chip ' + (_isHighRisk(sc, src.risk_label) ? 'cc_' : 'co_');
      riskChip.style.cssText = 'font-size:13px;padding:5px 14px';
      riskChip.textContent = (src.risk_label || '\u2014') + ' \u00b7 ' + (sc * 100).toFixed(0) + '%';
    }
    const riskPct = body.querySelector('.modal-risk-pct');
    if (riskPct) { riskPct.textContent = (sc * 100).toFixed(0) + '%'; riskPct.style.color = rCol; }
    const riskFill = body.querySelector('.modal-risk-fill');
    if (riskFill) { riskFill.style.width = sc * 100 + '%'; riskFill.style.background = rCol; }
    const riskLabel = body.querySelector('.modal-risk-label');
    if (riskLabel) { riskLabel.style.color = rCol; riskLabel.textContent = src.risk_label || '\u2014'; }
  }
}

function drawStats(d) {
  const ps = d.patients || [];
  const cr = ps.filter(p => _statusOf(p) === 'Critical').length;
  const un = ps.filter(p => _statusOf(p) === 'Unhealthy').length;
  const ok = ps.filter(p => _statusOf(p) === 'Healthy').length;
  const total = new Set(ps.map(p => p.patient_id)).size;
  cnt('s-total', total); cnt('s-crit', cr); cnt('s-unh', un); cnt('s-ok', ok);
  const critPct = total > 0 ? cr / total : 0;
  const unhPct = total > 0 ? un / total : 0;
  setRing('ring-crit', cr, total || 1, critPct >= 0.15 ? 'critical' : critPct >= 0.05 ? 'watch' : '');
  setRing('ring-unh', un, total || 1, unhPct >= 0.30 ? 'critical' : unhPct >= 0.15 ? 'watch' : '');
  setRing('ring-ok', ok, total || 1, (critPct >= 0.15 || unhPct >= 0.25) ? 'watch' : '');
  if (IS_LIVE) {
    const s = d.summary || {};
    const ts = d.tick_stats || {};
    document.getElementById('s-days').textContent = 'Tick ' + (ts.tick || s.total_ticks || '—') + ' · live session';
    document.getElementById('chart-date').textContent = 'Tick ' + (ts.tick || '—') + ' · ' + new Date().toLocaleTimeString();
  } else {
    const h = d.system_health || {};
    document.getElementById('s-days').textContent = (h.days_processed || '—') + ' days processed';
    document.getElementById('chart-date').textContent = (d.day_summary?.sim_date || '') + ' · latest snapshot';
  }
}

// Leaderboard
function drawLb(rows) {
  const el = document.getElementById('lb-list');
  if (!rows.length) {
    el.innerHTML = '<div class="empty">No risk estimates yet — requires a loaded model and seven ' + (IS_LIVE ? 'ticks' : 'daily summaries') + '.</div>';
    return;
  }
  const emptyEl = el.querySelector('.empty');
  if (emptyEl) emptyEl.remove();
  const top8 = rows.slice(0, 8);
  const existingRows = [...el.querySelectorAll('.lb-row')];

  top8.forEach((r, i) => {
    const sc = r.risk_score || 0;
    const pct = sc * 100;
    const barColor = _isHighRisk(sc, r.risk_label) ? 'var(--rose)' : pct >= 20 ? 'var(--amber)' : 'var(--teal)';
    const rankClass = i === 0 ? 'gold' : i === 1 ? 'silver' : i === 2 ? 'bronze' : '';
    const pidNum = Number(r.patient_id);
    if (existingRows[i]) {
      const row = existingRows[i];
      row.onclick = () => openModal(pidNum);
      const rank = row.querySelector('.lb-rank');
      if (rank) { rank.className = 'lb-rank ' + rankClass; rank.textContent = i + 1; }
      const name = row.querySelector('.lb-name');
      if (name) name.textContent = 'Patient ' + pidNum;
      const fill = row.querySelector('.risk-bar-fill');
      if (fill) { fill.style.width = pct + '%'; fill.style.background = barColor; }
      const pctEl = row.querySelector('.risk-pct');
      if (pctEl) { pctEl.style.color = barColor; pctEl.textContent = pct.toFixed(0) + '%'; }
    } else {
      const div = document.createElement('div');
      div.className = 'lb-row';
      div.onclick = () => openModal(pidNum);
      div.innerHTML = `<div class="lb-rank ${rankClass}">${i + 1}</div>
        <div><div class="lb-name">Patient ${esc(pidNum)}</div></div>
        <div class="risk-bar-track"><div class="risk-bar-fill" style="width:${pct}%;background:${barColor}"></div></div>
        <span class="risk-pct" style="color:${barColor}">${pct.toFixed(0)}%</span>`;
      div.style.opacity = '0';
      el.appendChild(div);
      requestAnimationFrame(() => { div.style.animation = `ptRowIn .22s cubic-bezier(.22,1,.36,1) ${i * 30}ms both`; });
    }
  });
  while (el.querySelectorAll('.lb-row').length > top8.length) {
    el.lastElementChild.remove();
  }
}

function _alertKey(a, idx) {
  return String(a.id ?? `${a.patient_id}_${a.alert_type || a.type || ''}_${a.tick ?? a.timestamp ?? idx}`);
}

function _alertFactors(a) {
  let raw = a && a.top_factors;
  if (!raw && a && a.details) {
    let det = a.details;
    if (typeof det === 'string') { try { det = JSON.parse(det); } catch { det = null; } }
    if (det && typeof det === 'object') raw = det.top_factors;
  }
  if (typeof raw === 'string') { try { raw = JSON.parse(raw); } catch { raw = []; } }
  return Array.isArray(raw) ? raw : [];
}

function _alertScoreText(a, isCritical) {
  let val = a ? a.confidence : null;
  if (val == null && !isCritical && a) {
    val = a.risk_score != null ? a.risk_score : (a.details && a.details.risk_score);
  }
  if (val == null) return '';
  return ((+val || 0) * 100).toFixed(0) + (isCritical ? '% conf' : '% risk');
}

// Live alerts sidebar
function drawAlertPrev(als) {
  const el = document.getElementById('alerts-prev');
  const top7 = als.slice(0, 7);

  const existingMap = {};
  el.querySelectorAll('.alert-row[data-key]').forEach(row => { existingMap[row.dataset.key] = row; });
  const newKeys = new Set(top7.map((a, idx) => _alertKey(a, idx)));

  let anyExiting = false;
  Object.entries(existingMap).forEach(([key, row]) => {
    if (!newKeys.has(key)) {
      anyExiting = true;
      row.classList.add('alert-exit');
      setTimeout(() => row.remove(), 280);
    }
  });

  if (!top7.length) {
    setTimeout(() => {
      if (!el.querySelectorAll('.alert-row[data-key]').length) {
        el.innerHTML = '<div class="empty">No active alerts</div>';
      }
    }, anyExiting ? 300 : 0);
    return;
  }

  const emptyEl = el.querySelector('.empty');
  if (emptyEl) emptyEl.remove();

  const frag = document.createDocumentFragment();
  const entering = [];
  top7.forEach((a, idx) => {
    const key = _alertKey(a, idx);
    const c = (a.alert_type || a.type || '') === 'critical';
    const fac = _alertFactors(a);
    const scoreTxt = _alertScoreText(a, c);
    const sig = `${a.patient_id}|${a.alert_type || a.type}|${a.sim_date || a.timestamp}|${scoreTxt}|${fac.slice(0, 3).join(',')}`;
    const html = `<div class="alert-dot ${c ? 'cr' : 'pr'}"></div>
      <div style="flex:1"><div class="alert-title">Patient ${esc(a.patient_id)} — ${esc(_tc(a.alert_type || a.type || 'Alert'))}</div>
      <div class="alert-meta">${esc(a.sim_date || a.timestamp || '')}${scoreTxt ? ' · ' + esc(scoreTxt) : ''}</div>
      ${fac.length ? '<div class="alert-meta">' + fac.slice(0, 3).map(x => esc(_translateFactor(x))).join(' · ') + '</div>' : ''}</div>
      <span class="alert-chip ${c ? 'cc_' : 'cw_'}">${c ? 'Critical' : 'Predictive'}</span>`;
    const pidNum = Number(a.patient_id);
    if (existingMap[key]) {
      if (existingMap[key].dataset.sig !== sig) {
        existingMap[key].dataset.sig = sig;
        existingMap[key].onclick = () => openModal(pidNum);
        existingMap[key].innerHTML = html;
      }
    } else {
      const div = document.createElement('div');
      div.className = 'alert-row alert-enter';
      div.dataset.key = key;
      div.dataset.sig = sig;
      div.onclick = () => openModal(pidNum);
      div.innerHTML = html;
      frag.appendChild(div);
      entering.push(div);
    }
  });
  if (entering.length) {
    el.appendChild(frag);
    requestAnimationFrame(() => {
      entering.forEach(div => {
        div.style.transition = 'opacity .3s cubic-bezier(.22,1,.36,1),transform .3s cubic-bezier(.22,1,.36,1),max-height .3s cubic-bezier(.22,1,.36,1)';
        div.style.opacity = '1';
        div.style.transform = 'none';
        div.style.maxHeight = '120px';
      });
    });
  }
}

// Vital severity thresholds & color ramps
const VITAL_THRESHOLDS = {
  'Heart Rate':   { watch: [100, null], critical: [120, null], low: [null, 50] },
  'Systolic BP':  { watch: [140, null], critical: [160, null], low: [null, 90] },
  'Diastolic BP': { watch: [90, null],  critical: [100, null], low: [null, 60] },
  'Temp×10':      { watch: [375, null], critical: [385, null], low: [null, 350] },
  'SpO\u2082':    { watch: [null, 93],  critical: [null, 90],  low: null },
};

function _vitalSeverity(label, value) {
  const th = VITAL_THRESHOLDS[label];
  if (!th) return '';
  if (th.critical) {
    if (th.critical[0] !== null && value >= th.critical[0]) return 'critical';
    if (th.critical[1] !== null && value <= th.critical[1]) return 'critical';
  }
  if (th.watch) {
    if (th.watch[0] !== null && value >= th.watch[0]) return 'watch';
    if (th.watch[1] !== null && value <= th.watch[1]) return 'watch';
  }
  if (th.low) {
    if (th.low[0] !== null && value >= th.low[0]) return 'watch';
    if (th.low[1] !== null && value <= th.low[1]) return 'watch';
  }
  return '';
}

function _lerpRGB(a, b, t) {
  return [
    Math.round(a[0] + (b[0] - a[0]) * t),
    Math.round(a[1] + (b[1] - a[1]) * t),
    Math.round(a[2] + (b[2] - a[2]) * t),
  ];
}

function _colFromStops(v, stops) {
  if (v == null || isNaN(v)) return '#7A6F62';
  if (v <= stops[0][0]) return `rgb(${stops[0][1].join(',')})`;
  for (let i = 1; i < stops.length; i++) {
    if (v <= stops[i][0]) {
      const t = (v - stops[i - 1][0]) / (stops[i][0] - stops[i - 1][0]);
      return `rgb(${_lerpRGB(stops[i - 1][1], stops[i][1], t).join(',')})`;
    }
  }
  return `rgb(${stops[stops.length - 1][1].join(',')})`;
}

const HR_STOPS = [
  [46, [220, 38, 38]], [55, [249, 115, 22]], [63, [22, 163, 74]],
  [78, [5, 150, 105]], [88, [22, 163, 74]], [100, [234, 179, 8]],
  [112, [249, 115, 22]], [125, [220, 60, 38]], [145, [220, 38, 38]],
];
const SPO2_STOPS = [
  [83, [220, 38, 38]], [88, [220, 60, 38]], [91, [249, 115, 22]],
  [93, [234, 179, 8]], [95, [22, 163, 74]], [99, [5, 150, 105]],
];
const ATTN_STOPS = [
  [0, [5, 150, 105]], [15, [22, 163, 74]], [50, [234, 179, 8]],
  [70, [249, 115, 22]], [85, [220, 60, 38]], [100, [220, 38, 38]],
];

function hrColor(v) { return _colFromStops(v, HR_STOPS); }
function spo2Color(v) { return _colFromStops(v, SPO2_STOPS); }
function attnColor(relPct) { return _colFromStops(relPct, ATTN_STOPS); }
function riskColor(score) {
  return _colFromStops((score || 0) * 100, [
    [0, [5, 150, 105]], [20, [22, 163, 74]], [40, [234, 179, 8]],
    [55, [249, 115, 22]], [75, [220, 60, 38]], [100, [220, 38, 38]],
  ]);
}

const SEV_BAR_BG = { critical: 'rgba(184,74,90,.68)', watch: 'rgba(201,106,30,.65)', '': '' };
const SEV_BAR_BORDER = { critical: '#B84A5A', watch: '#C96A1E', '': '' };
const DEFAULT_BAR_BG = ['rgba(184,74,90,.55)', 'rgba(201,106,30,.55)', 'rgba(200,168,75,.55)', 'rgba(42,125,107,.6)', 'rgba(60,166,140,.6)'];
const DEFAULT_BAR_BORDER = ['#B84A5A', '#C96A1E', '#C8A84B', '#2A7D6B', '#3CA68C'];

function setModalVitalsRange(range, btn) {
  _modalVitalsRange = range;
  document.querySelectorAll('#modal-range-ctrl .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
  const sliced = range === '7t' ? _modalVitalsHist.slice(-7) : range === '30t' ? _modalVitalsHist.slice(-30) : _modalVitalsHist;
  if (sliced.length > 1) _drawPatientTrendChart(sliced);
}

function _buildVitalsAverages(ps) {
  let sHR = 0, sSBP = 0, sDBP = 0, sTmp = 0, sSpO = 0;
  let cHR = 0, cSBP = 0, cDBP = 0, cTmp = 0, cSpO = 0;
  ps.forEach(p => {
    const hr = p.avg_heart_rate ?? p.heart_rate;
    if (hr != null) { sHR += hr; cHR++; }
    const sbp = p.avg_systolic ?? p.systolic_bp;
    if (sbp != null) { sSBP += sbp; cSBP++; }
    const dbp = p.avg_diastolic ?? p.diastolic_bp;
    if (dbp != null) { sDBP += dbp; cDBP++; }
    const tmp = p.avg_temp ?? p.body_temp;
    if (tmp != null) { sTmp += tmp; cTmp++; }
    const spo = p.avg_spo2 ?? p.spo2;
    if (spo != null) { sSpO += spo; cSpO++; }
  });
  return {
    avg_heart_rate: cHR ? sHR / cHR : 0,
    avg_systolic:   cSBP ? sSBP / cSBP : 0,
    avg_diastolic:  cDBP ? sDBP / cDBP : 0,
    avg_temp:       cTmp ? sTmp / cTmp : 0,
    avg_spo2:       cSpO ? sSpO / cSpO : 0,
  };
}

function _drawVitalsBar(d) {
  const avgs = _buildVitalsAverages(d.patients || []);
  const labels = ['Heart Rate', 'Systolic BP', 'Diastolic BP', 'Temp\u00d710', 'SpO\u2082'];
  const rawVals = [
    avgs.avg_heart_rate || 0,
    avgs.avg_systolic || 0,
    avgs.avg_diastolic || 0,
    (avgs.avg_temp || 0) * 10,
    avgs.avg_spo2 || 0,
  ];
  const bgColors = rawVals.map((v, i) => {
    const sev = _vitalSeverity(labels[i], v);
    return sev ? SEV_BAR_BG[sev] : DEFAULT_BAR_BG[i];
  });
  const bdColors = rawVals.map((v, i) => {
    const sev = _vitalSeverity(labels[i], v);
    return sev ? SEV_BAR_BORDER[sev] : DEFAULT_BAR_BORDER[i];
  });
  if (vCh) {
    vCh.data.datasets[0].data = rawVals;
    vCh.data.datasets[0].backgroundColor = bgColors;
    vCh.data.datasets[0].borderColor = bdColors;
    vCh.update('none');
  } else if (rawVals[0] || rawVals[1]) {
    const vc = document.getElementById('vitals-chart').getContext('2d');
    vCh = new Chart(vc, {
      type: 'bar',
      data: {
        labels,
        datasets: [{ data: rawVals, backgroundColor: bgColors, borderColor: bdColors, borderWidth: 2, borderRadius: 10, borderSkipped: false }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: ctx => {
                const lbl = labels[ctx.dataIndex];
                const v = ctx.parsed.y;
                const sev = _vitalSeverity(lbl, v);
                const tag = sev === 'critical' ? ' ⚠ Critical' : sev === 'watch' ? ' ⬆ Watch' : '';
                return ` ${v.toFixed(lbl === 'Temp\u00d710' ? 1 : 0)}${tag}`;
              },
            },
          },
        },
        scales: {
          y: { grid: { color: 'rgba(26,22,17,.05)' }, ticks: { color: '#7A6F62', font: { size: 10, family: 'DM Sans' } }, border: { dash: [3, 3] } },
          x: { grid: { display: false }, ticks: { color: '#7A6F62', font: { size: 10, weight: '600', family: 'DM Sans' } } },
        },
        animation: { duration: 300, easing: 'easeOutQuart' },
      },
    });
  }
}

function drawCharts(d) {
  const ps = d.patients || [];
  const cr = ps.filter(p => _statusOf(p) === 'Critical').length;
  const un = ps.filter(p => _statusOf(p) === 'Unhealthy').length;
  const ok = ps.filter(p => _statusOf(p) === 'Healthy').length;
  if (dCh) {
    dCh.data.datasets[0].data = [ok, un, cr];
    dCh.update('none');
  } else {
    const dc = document.getElementById('donut-chart').getContext('2d');
    dCh = new Chart(dc, {
      type: 'doughnut',
      data: {
        labels: ['Healthy', 'Unhealthy', 'Critical'],
        datasets: [{
          data: [ok, un, cr],
          backgroundColor: ['rgba(42,125,107,.7)', 'rgba(201,106,30,.7)', 'rgba(184,74,90,.7)'],
          borderColor: ['#2A7D6B', '#C96A1E', '#B84A5A'],
          borderWidth: 2,
          hoverOffset: 6,
        }],
      },
      options: {
        cutout: '74%',
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: 'bottom', labels: { padding: 13, font: { size: 11, family: 'DM Sans' }, color: '#7A6F62' } } },
        animation: { duration: 300 },
      },
    });
  }
  _drawVitalsBar(d);
}

// Patient table
async function loadPts() {
  try {
    PTS = await ft('/api/patients');
    renderPts(PTS);
  } catch (e) { console.error(e); }
}

function ptPage(dir) {
  const q = sQ.toLowerCase();
  const f = q ? PTS.filter(p => String(p.patient_id).includes(q)) : PTS;
  const sorted = f.slice().sort((a, b) => a.patient_id - b.patient_id);
  const pages = Math.ceil(sorted.length / PT_PER_PAGE);
  _ptPage = Math.max(0, Math.min(_ptPage + dir, pages - 1));
  _renderPtPage(sorted, pages);
}

function renderPts(pts) {
  const q = sQ.toLowerCase();
  const f = q ? pts.filter(p => String(p.patient_id).includes(q)) : pts;
  const sorted = f.slice().sort((a, b) => a.patient_id - b.patient_id);
  const pages = Math.ceil(sorted.length / PT_PER_PAGE);
  _ptPage = Math.min(_ptPage, Math.max(0, pages - 1));
  document.getElementById('pt-title').textContent = (IS_LIVE ? 'Live Patients ' : 'Patient Registry ') + '(' + f.length + ')';
  _renderPtPage(sorted, pages);
}

function _vitalCell(val, unit) {
  if (val == null) return '<span class="vital-missing" data-tip="Empty — sensor failure">—</span>';
  return `<span class="vv">${Number(val).toFixed(unit === 'bpm' || unit === 'mmHg' ? 0 : 1)}\u00a0${esc(unit)}</span>`;
}

function _updateVital(td, val, unit) {
  const newText = val == null ? null : Number(val).toFixed(unit === 'bpm' || unit === 'mmHg' ? 0 : 1) + '\u00a0' + unit;
  const vv = td.querySelector('.vv');
  if (vv) {
    if (vv.textContent === newText) return;
    if (val == null) td.innerHTML = _vitalCell(val, unit);
    else vv.textContent = newText;
    return;
  }
  td.innerHTML = _vitalCell(val, unit);
}

function _renderPtPage(sorted, pages) {
  const tb = document.getElementById('pt-tbody');
  if (!sorted.length) {
    tb.innerHTML = '<tr><td colspan="8" class="empty">No patients found</td></tr>';
    document.getElementById('pt-pagination').style.display = 'none';
    return;
  }
  const start = _ptPage * PT_PER_PAGE;
  const slice = sorted.slice(start, start + PT_PER_PAGE);

  const emptyRow = tb.querySelector('.empty');
  if (emptyRow) { const tr = emptyRow.closest('tr'); if (tr) tr.remove(); }

  const existing = {};
  tb.querySelectorAll('tr[data-pid]').forEach(row => { existing[row.dataset.pid] = row; });
  const newPids = new Set(slice.map(p => String(p.patient_id)));
  Object.keys(existing).forEach(pid => { if (!newPids.has(pid)) existing[pid].remove(); });

  slice.forEach(p => {
    const pid = String(p.patient_id);
    const pidNum = Number(p.patient_id);
    const sc = p.risk_score;
    const hasSc = sc != null && p.risk_label && p.risk_label !== '—';
    let st = p.status || p.worst_status;
    if (!st || st === 'Unknown') st = (hasSc && _isHighRisk(sc, p.risk_label)) ? 'Critical' : 'Healthy';
    const cls = hasSc ? _riskClass(sc, p.risk_label) : '';
    const ch = _statusChipClass(st);
    const spo2 = p.avg_spo2 ?? p.spo2;
    const hr = p.avg_heart_rate ?? p.heart_rate;
    const sbp = p.avg_systolic ?? p.systolic_bp;
    const row = existing[pid];
    if (row) {
      const cells = row.children;
      const chipEl = cells[1].querySelector('.chip');
      if (chipEl && chipEl.textContent !== st) { chipEl.className = 'chip ' + ch; chipEl.textContent = st; }
      const rb = cells[2].querySelector('.rb');
      if (rb && rb.className !== 'rb ' + cls) rb.className = 'rb ' + cls;
      const rf = cells[2].querySelector('.rf');
      if (rf) {
        if (hasSc) {
          rf.classList.remove('pending');
          rf.style.width = sc * 100 + '%';
        } else if (!rf.classList.contains('pending')) {
          rf.classList.add('pending');
          rf.style.width = '0%';
        }
      }
      const rv = cells[2].querySelector('.rv');
      if (rv) {
        rv.style.opacity = hasSc ? '1' : '.3';
        rv.textContent = hasSc ? (sc * 100).toFixed(0) + '%' : '—';
      }
      const dateT = p.sim_date || p.tick_time || '—';
      if (cells[3].textContent !== dateT) cells[3].textContent = dateT;
      _updateVital(cells[4], spo2, '%');
      _updateVital(cells[5], hr, 'bpm');
      _updateVital(cells[6], sbp, 'mmHg');
    } else {
      const tr = document.createElement('tr');
      tr.dataset.pid = pid;
      tr.onclick = () => openModal(pidNum);
      tr.innerHTML = `<td>#${esc(pidNum)}</td><td><span class="chip ${ch}">${esc(st)}</span></td>
        <td><div class="rb ${cls}" style="width:110px"><div class="rt"><div class="rf${hasSc ? '' : ' pending'}" style="width:${hasSc ? sc * 100 : 0}%"></div></div><span class="rv" style="opacity:${hasSc ? 1 : .3}">${hasSc ? (sc * 100).toFixed(0) + '%' : '—'}</span></div></td>
        <td style="font-size:11px">${esc(p.sim_date || p.tick_time || '—')}</td>
        <td>${_vitalCell(spo2, '%')}</td><td>${_vitalCell(hr, 'bpm')}</td><td>${_vitalCell(sbp, 'mmHg')}</td>
        <td><button class="pill" style="font-size:11px;padding:4px 10px" onclick="event.stopPropagation();openModal(${pidNum})">Detail</button></td>`;
      tb.appendChild(tr);
      tr.style.opacity = '0';
      requestAnimationFrame(() => { tr.style.animation = 'ptRowIn .18s cubic-bezier(.22,1,.36,1) both'; });
    }
  });
  const pg = document.getElementById('pt-pagination');
  pg.style.display = pages > 1 ? 'flex' : 'none';
  document.getElementById('pt-page-info').textContent = `Page ${_ptPage + 1} of ${pages}`;
  document.getElementById('pt-prev').style.display = _ptPage === 0 ? 'none' : 'inline-block';
  document.getElementById('pt-next').style.display = _ptPage >= pages - 1 ? 'none' : 'inline-block';
}

// Human-readable translations for Stage-1 and all 43 Stage-2 RISK_FEATURE_NAMES
const _VITAL_NICE = {
  heart_rate: 'Heart Rate',
  systolic_bp: 'Systolic BP',
  diastolic_bp: 'Diastolic BP',
  body_temp: 'Temperature',
  spo2: 'SpO₂',
};
const _STAT_NICE = {
  mean: 'Avg',
  std: 'Variability',
  min: 'Low',
  max: 'Peak',
  slope: 'Trend',
  mrv: 'Latest',
};
const FACTOR_TRANSLATIONS = {
  heart_rate: 'Heart Rate',
  systolic_bp: 'Systolic BP',
  diastolic_bp: 'Diastolic BP',
  body_temp: 'Temperature',
  spo2: 'SpO₂',
  activity: 'Activity Level',
  delta_hr: 'Heart Rate Shift',
  delta_spo2: 'SpO₂ Drop',
  resting_high_hr_days: 'Elevated Resting HR Days',
  low_spo2_days: 'Low SpO₂ Days',
  fever_days: 'Fever Days',
  spo2_temp_danger_days: 'SpO₂ + Fever Risk Days',
  critical_escalation: 'Critical Escalation',
  activity_decline: 'Mobility Decline',
  hr_activity_mismatch: 'HR / Activity Mismatch',
  max_systolic_slope: 'Peak BP Trend',
  spo2_min_slope: 'Min SpO₂ Trend',
  critical_ratio: 'Critical Reading Ratio',
  confidence_trend: 'Confidence Shift',
  max_heart_rate_max: '7-Day Peak HR',
  min_spo2_min: '7-Day Lowest SpO₂',
};
Object.entries(_VITAL_NICE).forEach(([vKey, vLbl]) => {
  Object.entries(_STAT_NICE).forEach(([sKey, sLbl]) => {
    FACTOR_TRANSLATIONS[`${vKey}_${sKey}`] = `${vLbl} (${sLbl})`;
  });
});

function _translateFactor(f) {
  return FACTOR_TRANSLATIONS[f] || String(f || '').replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

// Live monitor tab
async function loadLive() {
  try {
    const d = await ft('/api/live');
    if (typeof d.risk_threshold === 'number') RISK_THRESHOLD = d.risk_threshold;
    renderLive(d);
  } catch (e) {
    if (e.message !== 'training') console.error('live', e);
  }
}

function renderLive(d) {
  if (!d.session_id) {
    document.getElementById('lv-sess').textContent = d.message || 'No live session found.';
    ['lv-ticks', 'lv-pts', 'lv-hr'].forEach(id => { document.getElementById(id).textContent = '0'; });
    document.getElementById('lv-tbody').innerHTML = '<tr><td colspan="5" class="empty">No live session found. Waiting for data...</td></tr>';
    drawTickSeries([]);
    return;
  }
  const s = d.summary || {};
  document.getElementById('lv-sess').textContent = 'Session: ' + String(d.session_id).slice(0, 20);
  document.getElementById('lv-badge').style.display = 'inline-flex';
  cnt('lv-ticks', s.total_ticks || 0);
  cnt('lv-pts', s.total_patients || 0);
  cnt('lv-hr', s.high_risk_patients || 0);
  drawTickSeries(d.tick_series || []);

  const preds = d.predictions || [];
  const tb = document.getElementById('lv-tbody');
  if (!preds.length) {
    const t = s.total_ticks || 0;
    tb.innerHTML = t < 7
      ? `<tr><td colspan="5" class="empty">Risk estimates need seven ticks of history. Currently at tick ${esc(t)}.</td></tr>`
      : '<tr><td colspan="5" class="empty">Waiting for model risk estimates.</td></tr>';
    return;
  }

  const existing = {};
  tb.querySelectorAll('tr[data-pid]').forEach(row => { existing[row.dataset.pid] = row; });
  const newPids = new Set(preds.map(p => String(p.patient_id)));
  Object.entries(existing).forEach(([pid, row]) => {
    if (!newPids.has(pid)) { row.style.opacity = '0'; setTimeout(() => row.remove(), 200); }
  });
  tb.querySelectorAll('tr:not([data-pid])').forEach(r => r.remove());

  preds.forEach((p, i) => {
    const pid = String(p.patient_id);
    const pidNum = Number(p.patient_id);
    const sc = p.risk_score || 0;
    const cls = _riskClass(sc, p.risk_label);
    const chipCls = _riskChipClass(sc, p.risk_label);
    let fac = [];
    try { fac = typeof p.top_factors === 'string' ? JSON.parse(p.top_factors) : (p.top_factors || []); } catch {}
    const facStr = fac.slice(0, 2).map(f => _translateFactor(f)).join(', ') || '—';
    const row = existing[pid];
    if (row) {
      const chip = row.querySelector('.chip');
      if (chip) { chip.className = 'chip ' + chipCls; chip.textContent = p.risk_label || '—'; }
      const rb = row.querySelector('.rb');
      if (rb) rb.className = 'rb ' + cls;
      const rf = row.querySelector('.rf');
      if (rf) rf.style.width = sc * 100 + '%';
      const rv = row.querySelector('.rv');
      if (rv) rv.textContent = (sc * 100).toFixed(0) + '%';
      const cells = row.children;
      if (cells[3]) cells[3].textContent = facStr;
      if (cells[4]) cells[4].textContent = p.computed_at_time || '—';
    } else {
      const tr = document.createElement('tr');
      tr.dataset.pid = pid;
      tr.style.cursor = 'pointer';
      tr.onclick = () => openModal(pidNum);
      tr.innerHTML = `<td>#${esc(pidNum)}</td>`
        + `<td><span class="chip ${chipCls}">${esc(p.risk_label || '—')}</span></td>`
        + `<td><div class="rb ${cls}" style="width:120px"><div class="rt"><div class="rf" style="width:0%"></div></div><span class="rv">${(sc * 100).toFixed(0)}%</span></div></td>`
        + `<td style="font-size:11px;color:var(--ink-muted)">${esc(facStr)}</td>`
        + `<td style="font-size:11px;color:var(--ink-muted)">${esc(p.computed_at_time || '—')}</td>`;
      tr.style.opacity = '0';
      tb.appendChild(tr);
      requestAnimationFrame(() => {
        tr.style.transition = 'opacity .25s ease ' + i * 20 + 'ms';
        tr.style.opacity = '1';
        setTimeout(() => {
          const rf = tr.querySelector('.rf');
          if (rf) rf.style.width = sc * 100 + '%';
        }, 80 + i * 20);
      });
    }
  });
}

function drawTickSeries(series) {
  const canvas = document.getElementById('ts-chart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!series.length) {
    if (tsCh) tsCh.destroy();
    tsCh = null;
    return;
  }
  const labels = series.map(t => 'Tick ' + t.tick);
  const hData = series.map(t => t.Healthy || 0);
  const uData = series.map(t => t.Unhealthy || 0);
  const cData = series.map(t => t.Critical || 0);
  if (tsCh) {
    tsCh.data.labels = labels;
    tsCh.data.datasets[0].data = hData;
    tsCh.data.datasets[1].data = uData;
    tsCh.data.datasets[2].data = cData;
    tsCh.update('none');
    return;
  }
  tsCh = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: 'Healthy', data: hData, borderColor: '#2A7D6B', backgroundColor: 'rgba(42,125,107,.12)', fill: true, tension: .4, pointRadius: 3, borderWidth: 2 },
        { label: 'Unhealthy', data: uData, borderColor: '#C96A1E', backgroundColor: 'rgba(201,106,30,.10)', fill: true, tension: .4, pointRadius: 3, borderWidth: 2 },
        { label: 'Critical', data: cData, borderColor: '#B84A5A', backgroundColor: 'rgba(184,74,90,.10)', fill: true, tension: .4, pointRadius: 3, borderWidth: 2 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: 'bottom', labels: { padding: 12, font: { size: 11, family: 'DM Sans' }, color: '#7A6F62' } } },
      scales: {
        y: { beginAtZero: true, grid: { color: 'rgba(26,22,17,.04)' }, ticks: { color: '#7A6F62', font: { size: 10, family: 'DM Sans' }, stepSize: 1 } },
        x: { grid: { display: false }, ticks: { color: '#7A6F62', font: { size: 10, family: 'DM Sans' }, maxTicksLimit: 12 } },
      },
      animation: { duration: 300, easing: 'easeOutQuart' },
    },
  });
}

// Alert history
async function loadAlerts(resetPage = false) {
  try {
    ALS = await ft('/api/alerts');
    if (resetPage) _alPage = 0;
    renderAlerts(ALS);
  } catch (e) { console.error(e); }
}

function alPage(dir) {
  const f = aFilt === 'all' ? ALS : ALS.filter(a => (a.type || a.alert_type || '') === aFilt);
  const pages = Math.ceil(f.length / AL_PER_PAGE);
  _alPage = Math.max(0, Math.min(_alPage + dir, pages - 1));
  renderAlerts(ALS);
}

function fAlert(t) {
  aFilt = t;
  _alPage = 0;
  ['all', 'crit', 'pred'].forEach(id => {
    const btn = document.getElementById('af-' + id);
    if (btn) btn.classList.toggle('active',
      (id === 'all' && t === 'all') || (id === 'crit' && t === 'critical') || (id === 'pred' && t === 'predictive'));
  });
  renderAlerts(ALS);
}

function renderAlerts(als) {
  const f = aFilt === 'all' ? als : als.filter(a => (a.type || a.alert_type || '') === aFilt);
  const el = document.getElementById('al-list');
  if (!f.length) {
    el.innerHTML = '<div class="empty">No alerts</div>';
    document.getElementById('al-pagination').style.display = 'none';
    return;
  }

  const pages = Math.ceil(f.length / AL_PER_PAGE);
  _alPage = Math.min(_alPage, Math.max(0, pages - 1));
  const slice = f.slice(_alPage * AL_PER_PAGE, (_alPage + 1) * AL_PER_PAGE);

  const existingMap = {};
  el.querySelectorAll('.alert-row[data-key]').forEach(row => { existingMap[row.dataset.key] = row; });
  const newKeys = new Set(slice.map((a, idx) => _alertKey(a, idx)));

  Object.entries(existingMap).forEach(([key, row]) => {
    if (!newKeys.has(key)) { row.classList.add('alert-exit'); setTimeout(() => row.remove(), 280); }
  });

  const entering = [];
  let newIdx = 0;
  slice.forEach((a, idx) => {
    const key = _alertKey(a, idx);
    const c = (a.alert_type || a.type || '') === 'critical';
    const fac = _alertFactors(a);
    const scoreTxt = _alertScoreText(a, c);
    const sig = `${a.patient_id}|${a.alert_type || a.type}|${a.sim_date || a.timestamp}|${scoreTxt}|${a.risk_label || ''}|${fac.slice(0, 3).join(',')}`;
    const html = `<div class="alert-dot ${c ? 'cr' : 'pr'}"></div>
      <div style="flex:1"><div class="alert-title">Patient ${esc(a.patient_id)} — ${esc(_tc(a.alert_type || a.type || 'Alert'))}</div>
      <div class="alert-meta">${esc(a.sim_date || a.timestamp || '—')}${scoreTxt ? ' · ' + esc(scoreTxt) : ''}${a.risk_label ? ' · ' + esc(_tc(a.risk_label)) : ''}</div>
      ${fac.length ? '<div class="alert-meta">' + fac.slice(0, 3).map(x => esc(_translateFactor(x))).join(' · ') + '</div>' : ''}</div>
      <span class="alert-chip ${c ? 'cc_' : 'cw_'}">${esc(_tc(a.type || a.alert_type || '—'))}</span>`;
    const pidNum = Number(a.patient_id);
    if (existingMap[key]) {
      if (existingMap[key].dataset.sig !== sig) {
        existingMap[key].dataset.sig = sig;
        existingMap[key].innerHTML = html;
      }
    } else {
      const row = document.createElement('div');
      row.className = 'alert-row';
      row.dataset.key = key;
      row.dataset.sig = sig;
      row.onclick = () => openModal(pidNum);
      row.innerHTML = html;
      let anchor = null;
      for (let j = idx + 1; j < slice.length; j++) {
        const nk = _alertKey(slice[j], j);
        if (existingMap[nk]) { anchor = existingMap[nk]; break; }
      }
      const delay = newIdx * 35;
      newIdx++;
      row.style.opacity = '0';
      row.style.transition = `opacity .2s ease ${delay}ms`;
      el.insertBefore(row, anchor);
      entering.push(row);
    }
  });
  if (entering.length) {
    requestAnimationFrame(() => {
      entering.forEach(row => {
        row.style.opacity = '';
        row.addEventListener('transitionend', () => { row.style.transition = ''; }, { once: true });
      });
    });
  }

  const pg = document.getElementById('al-pagination');
  pg.style.display = pages > 1 ? 'flex' : 'none';
  document.getElementById('al-page-info').textContent = `Page ${_alPage + 1} of ${pages}`;
  document.getElementById('al-prev').style.display = _alPage === 0 ? 'none' : 'inline-block';
  document.getElementById('al-next').style.display = _alPage >= pages - 1 ? 'none' : 'inline-block';
}

// Shared modal building blocks
const FEAT_LABELS = {
  heart_rate: 'Heart Rate', systolic_bp: 'Systolic BP', diastolic_bp: 'Diastolic BP',
  body_temp: 'Temperature', spo2: 'SpO₂', activity: 'Activity Level',
  delta_hr: 'HR Shift', delta_spo2: 'SpO₂ Shift',
};

function _destroyModalChart() {
  if (patientTrendChart) {
    patientTrendChart.destroy();
    patientTrendChart = null;
  }
  _modalVitalsHist = [];
}

function _buildVitalsHtml(vitals, liveDataAttr) {
  const items = [
    ['heart_rate', 'Heart Rate', 'bpm', 0],
    ['systolic_bp', 'Systolic BP', 'mmHg', 0],
    ['diastolic_bp', 'Diastolic BP', 'mmHg', 0],
    ['body_temp', 'Temperature', '°C', 1],
    ['spo2', 'SpO\u2082', '%', 1],
  ];
  return '<div class="vc">' + items.map(([k, lbl, unit, dec]) => {
    const val = vitals[k];
    if (val == null) return '';
    const formatted = (+val).toFixed(dec) + (unit === '%' ? '%' : ' ' + unit);
    return liveDataAttr
      ? `<div class="vchip"><span>${lbl}</span><span data-vital="${k}">${formatted}</span></div>`
      : `<div class="vchip"><span>${lbl}</span>${formatted}</div>`;
  }).join('') + '</div>';
}

function _buildRiskCardHtml(pr, subLine) {
  if (!pr || pr.risk_score == null) return '';
  const sc = pr.risk_score || 0;
  const rCol = riskColor(sc);
  let fac = pr.top_factors || [];
  if (typeof fac === 'string') { try { fac = JSON.parse(fac); } catch { fac = []; } }
  return `<div class="div"></div><div style="font-family:'Playfair Display',serif;font-size:14px;font-weight:800;color:var(--ink);margin-bottom:12px">Rolling Risk Estimate</div>
    <div style="background:linear-gradient(135deg,var(--cream),white);border-radius:16px;padding:18px;border:1px solid rgba(0,0,0,.06)">
      <div style="display:flex;align-items:center;gap:16px;margin-bottom:12px">
        <div class="modal-risk-pct" style="font-family:'Playfair Display',serif;font-size:36px;font-weight:900;color:${rCol}">${(sc * 100).toFixed(0)}%</div>
        <div><div class="modal-risk-label" style="font-size:14px;font-weight:700;color:${rCol}">${esc(pr.risk_label || '\u2014')}</div>
        <div style="font-family:'Lora',serif;font-style:italic;font-size:11px;color:var(--ink-muted)">${esc(subLine)}</div></div>
        <div style="flex:1"><div style="width:100%;height:8px;background:var(--cream-dark);border-radius:5px;overflow:hidden"><div class="modal-risk-fill" style="height:100%;width:${sc * 100}%;background:${rCol};border-radius:5px;transition:width .35s ease"></div></div></div>
      </div>
      ${fac.length ? `<div style="display:flex;flex-wrap:wrap;gap:6px">${fac.map(f => `<span class="chip ci_">${esc(_translateFactor(f))}</span>`).join('')}</div>` : ''}
    </div>`;
}

function _buildTrajectoryHtml(hist, unitLabel) {
  if (hist.length <= 2) return '';
  _modalVitalsHist = hist;
  _modalVitalsRange = 'all';
  return `<div class="div"></div>
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px">
      <div style="font-family:'Playfair Display',serif;font-size:14px;font-weight:800;color:var(--ink)">Vitals Trajectory</div>
      <div class="seg-ctrl" id="modal-range-ctrl">
        <button class="seg-btn active" onclick="setModalVitalsRange('all',this)">All</button>
        <button class="seg-btn" onclick="setModalVitalsRange('7t',this)">7 ${esc(unitLabel)}</button>
        <button class="seg-btn" onclick="setModalVitalsRange('30t',this)">30 ${esc(unitLabel)}</button>
      </div>
    </div>
    <div style="height:230px;background:var(--cream);border-radius:12px;padding:8px"><canvas id="patient-trend-chart"></canvas></div>`;
}

function _buildTimelineHtml(hist, isLive) {
  if (hist.length <= 1) return '';
  const tiles = hist.slice(-25).map(t => {
    const tst = isLive ? (t.status || 'Unknown') : (t.worst_status || t.status || 'Unknown');
    const bg = tst === 'Critical' ? 'var(--rose)' : tst === 'Unhealthy' ? 'var(--amber)' : 'var(--teal)';
    const title = isLive ? `Tick ${esc(t.tick)}: ${esc(tst)}` : `${esc(tst)}: ${esc(t.sim_date || '')}`;
    const label = isLive ? esc(t.tick) : esc(t.sim_date ? String(t.sim_date).slice(-2) : '');
    return `<div style="width:20px;height:20px;border-radius:4px;background:${bg};display:flex;align-items:center;justify-content:center;font-size:8px;font-weight:700;color:white" title="${title}">${label}</div>`;
  }).join('');
  return `<div class="div"></div><div style="font-family:'Playfair Display',serif;font-size:14px;font-weight:800;color:var(--ink);margin-bottom:12px">Status Timeline</div>
    <div class="modal-timeline" style="display:flex;gap:3px;overflow-x:auto;padding:4px 0">${tiles}</div>`;
}

// Patient detail modal
async function openModal(pid) {
  _destroyModalChart();
  openModalPid = pid;
  document.getElementById('m-title').textContent = 'Patient #' + pid;
  const ov = document.getElementById('m-ov');
  const mod = ov.querySelector('.mod');
  if (mod) mod.scrollTop = 0;
  ov.classList.add('open');

  const knownPred = _ov_pred_map[pid] ? Object.assign({}, _ov_pred_map[pid]) : null;
  document.getElementById('m-body').innerHTML = '<div style="text-align:center;padding:40px"><div class="ld"></div></div>';

  if (IS_LIVE) {
    try {
      const r = await ft('/api/patient/' + pid);
      if (r.found) {
        renderLivePatientModal(r.patient, r.session_id);
        return;
      }
    } catch {}
  }
  try {
    const d = await ft('/api/patients/' + pid);
    if (!d.latest_prediction && knownPred && knownPred.risk_score != null) {
      d.latest_prediction = Object.assign({}, knownPred);
    }
    renderModal(d);
  } catch {
    document.getElementById('m-body').innerHTML = '<div class="empty">Failed to load patient data</div>';
  }
}

function closeModal() {
  openModalPid = null;
  _destroyModalChart();
  const ov = document.getElementById('m-ov');
  ov.classList.remove('open');
  const mod = ov.querySelector('.mod');
  if (mod) setTimeout(() => { mod.scrollTop = 0; }, 320);
}

function bgClose(e) {
  if (e.target.id === 'm-ov') closeModal();
}

function renderLivePatientModal(p, sid) {
  const body = document.getElementById('m-body');
  let st = p.status || p.worst_status;
  if (!st || st === 'Unknown') st = 'Healthy';
  const sch = _statusChipClass(st);
  const pr = p.prediction;
  const hist = p.history || [];
  const att = p.attention || {};
  const existing = body.querySelector('[data-modal-pid]');

  // Fall back to full render if risk card or chart just became available
  const needsRiskMount = Boolean(pr && pr.risk_score != null && !existing?.querySelector('.modal-risk-pct'));
  const needsChartMount = Boolean(hist.length > 2 && !existing?.querySelector('#patient-trend-chart'));

  if (existing && existing.dataset.modalPid === String(p.patient_id || openModalPid) && !needsRiskMount && !needsChartMount) {
    const stChip = existing.querySelector('.modal-status-chip');
    if (stChip) { stChip.className = 'chip modal-status-chip ' + sch; stChip.textContent = st; }
    const confChip = existing.querySelector('.modal-conf-chip');
    if (confChip && p.confidence != null) confChip.textContent = 'Conf ' + (p.confidence * 100).toFixed(0) + '%';
    const riskChip = existing.querySelector('.modal-risk-chip');
    if (riskChip && pr) {
      riskChip.className = 'chip modal-risk-chip ' + (_isHighRisk(pr.risk_score, pr.risk_label) ? 'cc_' : 'co_');
      riskChip.style.cssText = 'font-size:13px;padding:5px 14px';
      riskChip.textContent = (pr.risk_label || '\u2014') + ' \u00b7 ' + ((pr.risk_score || 0) * 100).toFixed(0) + '%';
    }
    const tickEl = existing.querySelector('.modal-tick');
    if (tickEl) tickEl.textContent = 'Live Session: ' + sid + ' \u00b7 Tick ' + (p.tick || '\u2014');
    const vmap = { heart_rate: ['bpm', 0], systolic_bp: ['mmHg', 0], diastolic_bp: ['mmHg', 0], body_temp: ['\u00b0C', 1], spo2: ['%', 1] };
    Object.entries(vmap).forEach(([k, [unit, dec]]) => {
      const vel = existing.querySelector('[data-vital="' + k + '"]');
      if (vel && p[k] != null) vel.textContent = (+p[k]).toFixed(dec) + (unit === '%' ? '%' : ' ' + unit);
    });
    if (att && Object.keys(att).length > 0) {
      const sorted = Object.entries(att).sort((a, b) => b[1] - a[1]).slice(0, 4);
      const maxW = sorted[0] ? sorted[0][1] : 1;
      sorted.forEach(([k, v]) => {
        const bar = existing.querySelector('[data-att="' + k + '"]');
        const num = existing.querySelector('[data-att-num="' + k + '"]');
        const pct = (v / maxW) * 100;
        const col = attnColor(pct);
        if (bar) { bar.style.width = pct + '%'; bar.style.background = col; }
        if (num) { num.textContent = (v * 100).toFixed(0) + '%'; num.style.color = col; }
      });
    }
    if (pr && pr.risk_score != null) {
      const sc = pr.risk_score || 0;
      const rCol = riskColor(sc);
      const riskPct = existing.querySelector('.modal-risk-pct');
      if (riskPct) { riskPct.textContent = (sc * 100).toFixed(0) + '%'; riskPct.style.color = rCol; }
      const riskLabel = existing.querySelector('.modal-risk-label');
      if (riskLabel) { riskLabel.style.color = rCol; riskLabel.textContent = pr.risk_label || '\u2014'; }
      const riskFill = existing.querySelector('.modal-risk-fill');
      if (riskFill) { riskFill.style.width = sc * 100 + '%'; riskFill.style.background = rCol; }
    }
    const timeline = existing.querySelector('.modal-timeline');
    if (timeline && hist.length > 1) {
      timeline.innerHTML = hist.slice(-25).map(t => {
        const tst = t.status || 'Unknown';
        const bg = tst === 'Critical' ? 'var(--rose)' : tst === 'Unhealthy' ? 'var(--amber)' : 'var(--teal)';
        return `<div style="width:20px;height:20px;border-radius:4px;background:${bg};display:flex;align-items:center;justify-content:center;font-size:8px;font-weight:700;color:white" title="Tick ${esc(t.tick)}: ${esc(tst)}">${esc(t.tick)}</div>`;
      }).join('');
    }
    if (hist.length > 2 && patientTrendChart) {
      _modalVitalsHist = hist;
      const sliced = _modalVitalsRange === '7t' ? hist.slice(-7) : _modalVitalsRange === '30t' ? hist.slice(-30) : hist;
      patientTrendChart.data.labels = sliced.map(t => 'Tick ' + t.tick);
      patientTrendChart.data.datasets[0].data = sliced.map(t => t.heart_rate ?? t.avg_heart_rate);
      patientTrendChart.data.datasets[1].data = sliced.map(t => t.spo2 ?? t.avg_spo2);
      patientTrendChart.update('none');
    }
    return;
  }

  _destroyModalChart();
  let h = `<div data-modal-pid="${esc(p.patient_id || openModalPid)}">
    <div class="modal-tick" style="margin-bottom:6px;font-family:'Lora',serif;font-style:italic;font-size:11px;color:var(--ink-muted)">Live Session: ${esc(sid)} \u00b7 Tick ${esc(p.tick || '\u2014')}</div>
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:16px">
      <span class="chip modal-status-chip ${sch}" style="font-size:13px;padding:5px 14px">${esc(st)}</span>
      ${p.confidence != null ? `<span class="chip ci_ modal-conf-chip">Conf ${((p.confidence || 0) * 100).toFixed(0)}%</span>` : ''}
      ${pr && pr.risk_score != null ? `<span class="chip modal-risk-chip ${_isHighRisk(pr.risk_score, pr.risk_label) ? 'cc_' : 'co_'}" style="font-size:13px;padding:5px 14px">${esc(pr.risk_label || '\u2014')} \u00b7 ${((pr.risk_score || 0) * 100).toFixed(0)}%</span>` : ''}
    </div>`
    + _buildVitalsHtml(p, true);

  if (att && Object.keys(att).length > 0) {
    const sorted = Object.entries(att).sort((a, b) => b[1] - a[1]).slice(0, 4);
    const maxW = sorted[0] ? sorted[0][1] : 1;
    h += `<div class="div"></div><div style="font-family:'Playfair Display',serif;font-size:14px;font-weight:800;color:var(--ink);margin-bottom:12px">Feature Importance</div>
      <div style="display:flex;flex-direction:column;gap:8px">${sorted.map(([k, v]) => {
        const pct = (v / maxW) * 100;
        const col = attnColor(pct);
        return `<div style="display:flex;align-items:center;gap:10px"><div style="width:90px;font-size:11px;font-weight:600;color:var(--ink-soft)">${esc(FEAT_LABELS[k] || k)}</div>
          <div style="flex:1;height:10px;background:var(--cream);border-radius:5px;overflow:hidden"><div data-att="${esc(k)}" data-att-target="${pct}" style="height:100%;width:0%;background:${col};border-radius:5px;transition:width .45s cubic-bezier(.22,1,.36,1),background .35s ease"></div></div>
          <div data-att-num="${esc(k)}" style="width:40px;text-align:right;font-size:11px;font-weight:700;color:${col}">${(v * 100).toFixed(0)}%</div></div>`;
      }).join('')}</div>`;
  }

  h += _buildRiskCardHtml(pr, 'Model: ' + (pr?.model || 'Hearth Model'));
  h += _buildTrajectoryHtml(hist, 'Ticks');
  h += _buildTimelineHtml(hist, true);
  h += '</div>';
  body.innerHTML = h;
  requestAnimationFrame(() => {
    body.querySelectorAll('[data-att-target]').forEach(bar => { bar.style.width = bar.dataset.attTarget + '%'; });
  });
  if (hist.length > 2) setTimeout(() => _drawPatientTrendChart(hist), 50);
}

function _drawPatientTrendChart(hist) {
  const canvas = document.getElementById('patient-trend-chart');
  if (!canvas) return;
  const canvasCtx = canvas.getContext('2d');
  if (patientTrendChart) { patientTrendChart.destroy(); patientTrendChart = null; }
  const hrSeries = hist.map(t => t.heart_rate ?? t.avg_heart_rate);
  const spo2Series = hist.map(t => t.spo2 ?? t.avg_spo2);
  const hrLast = hrSeries[hrSeries.length - 1];
  const spo2Last = spo2Series[spo2Series.length - 1];

  const zonePlugin = {
    id: 'vitalZones',
    beforeDatasetsDraw(chart) {
      const { ctx: c, chartArea: ca, scales } = chart;
      if (!ca) return;
      function drawBands(scale, bands) {
        if (!scale) return;
        bands.forEach(([lo, hi, col]) => {
          const yT = scale.getPixelForValue(Math.min(hi, scale.max));
          const yB = scale.getPixelForValue(Math.max(lo, scale.min));
          if (yB <= yT || yT > ca.bottom || yB < ca.top) return;
          c.save(); c.fillStyle = col;
          c.fillRect(ca.left, Math.max(yT, ca.top), ca.width, Math.min(yB, ca.bottom) - Math.max(yT, ca.top));
          c.restore();
        });
      }
      drawBands(scales.y, [[120, 999, 'rgba(220,38,38,0.07)'], [100, 120, 'rgba(249,115,22,0.07)'], [60, 100, 'rgba(34,197,94,0.06)'], [0, 60, 'rgba(249,115,22,0.07)']]);
      drawBands(scales.y1, [[0, 90, 'rgba(220,38,38,0.08)'], [90, 93, 'rgba(249,115,22,0.07)'], [93, 101, 'rgba(34,197,94,0.06)']]);
    },
  };

  const gradPlugin = {
    id: 'yGrad',
    beforeDatasetsDraw(chart) {
      const { ctx: c, chartArea: ca, scales, data } = chart;
      if (!ca) return;
      function makeGrad(stops, scale) {
        const lo = scale.min, hi = scale.max, span = hi - lo || 1;
        const g = c.createLinearGradient(0, ca.bottom, 0, ca.top);
        stops.forEach(([val, rgb]) => {
          const t = Math.max(0, Math.min(1, (val - lo) / span));
          g.addColorStop(t, `rgb(${rgb.join(',')})`);
        });
        return g;
      }
      data.datasets[0].borderColor = makeGrad(HR_STOPS, scales.y);
      data.datasets[1].borderColor = makeGrad(SPO2_STOPS, scales.y1);
    },
  };

  patientTrendChart = new Chart(canvasCtx, {
    type: 'line',
    plugins: [zonePlugin, gradPlugin],
    data: {
      labels: hist.map(t => t.tick != null ? 'Tick ' + t.tick : (t.sim_date || t.timestamp || '')),
      datasets: [
        {
          label: 'Heart Rate',
          data: hrSeries,
          borderColor: '#22C55E',
          pointBackgroundColor: eCtx => hrColor(eCtx.parsed?.y),
          pointBorderColor: eCtx => hrColor(eCtx.parsed?.y),
          pointRadius: eCtx => (eCtx.parsed?.y >= 100 || eCtx.parsed?.y <= 55) ? 5 : 2,
          pointHoverRadius: 7, fill: false, tension: .35, borderWidth: 3, yAxisID: 'y',
        },
        {
          label: 'SpO\u2082',
          data: spo2Series,
          borderColor: '#10B981',
          pointBackgroundColor: eCtx => spo2Color(eCtx.parsed?.y),
          pointBorderColor: eCtx => spo2Color(eCtx.parsed?.y),
          pointRadius: eCtx => (eCtx.parsed?.y <= 93) ? 5 : 2,
          pointHoverRadius: 7, fill: false, tension: .35, borderWidth: 3, yAxisID: 'y1',
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: {
          position: 'bottom',
          labels: {
            padding: 10, font: { size: 10, family: 'DM Sans' }, boxWidth: 14,
            generateLabels: () => [
              { text: 'Heart Rate', strokeStyle: hrColor(hrLast), fillStyle: hrColor(hrLast), lineDash: [], hidden: false, datasetIndex: 0, lineWidth: 2 },
              { text: 'SpO\u2082', strokeStyle: spo2Color(spo2Last), fillStyle: spo2Color(spo2Last), lineDash: [], hidden: false, datasetIndex: 1, lineWidth: 2 },
            ],
          },
        },
        tooltip: {
          callbacks: {
            labelColor: tCtx => { const v = tCtx.parsed.y; const c = tCtx.datasetIndex === 0 ? hrColor(v) : spo2Color(v); return { borderColor: c, backgroundColor: c }; },
            label: tCtx => {
              const v = tCtx.parsed.y;
              if (v == null) return ' —';
              const sev = tCtx.datasetIndex === 0 ? (v >= 120 || v <= 50 ? '⚠ Critical' : v >= 100 ? '↗ Watch' : '') : (v <= 90 ? '⚠ Critical' : v <= 93 ? '↗ Watch' : '');
              return ` ${v.toFixed(1)}${sev ? ' — ' + sev : ''}`;
            },
          },
        },
      },
      scales: {
        y: { type: 'linear', position: 'left', title: { display: true, text: 'HR (bpm)', font: { size: 9, weight: '600' }, color: hrColor(hrLast) }, ticks: { color: '#7A6F62', font: { size: 9 } }, grid: { color: 'rgba(26,22,17,.04)' } },
        y1: { type: 'linear', position: 'right', title: { display: true, text: 'SpO\u2082 (%)', font: { size: 9, weight: '600' }, color: spo2Color(spo2Last) }, ticks: { color: '#7A6F62', font: { size: 9 } }, grid: { drawOnChartArea: false }, min: 85, max: 100 },
        x: { grid: { display: false }, ticks: { color: '#7A6F62', font: { size: 8 }, maxTicksLimit: 10 } },
      },
      animation: { duration: 350, easing: 'easeOutQuart' },
    },
  });
}

function renderModal(d) {
  _destroyModalChart();
  const cs = d.current_status || {};
  const pr = d.latest_prediction;
  const ctx = d.context_metrics || {};
  let st = cs.status || cs.worst_status;
  if (!st || st === 'Unknown') st = 'Healthy';
  const sch = _statusChipClass(st);
  const vitals = {
    heart_rate: cs.avg_heart_rate ?? cs.heart_rate,
    systolic_bp: cs.avg_systolic ?? cs.systolic_bp,
    diastolic_bp: cs.avg_diastolic ?? cs.diastolic_bp,
    body_temp: cs.avg_temp ?? cs.body_temp,
    spo2: cs.avg_spo2 ?? cs.spo2,
  };
  let h = `<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:16px">
    <span class="chip ${sch}" style="font-size:13px;padding:5px 14px">${esc(st)}</span>
    ${cs.confidence != null ? `<span class="chip ci_">Conf ${((cs.confidence || 0) * 100).toFixed(0)}%</span>` : ''}
    ${pr && pr.risk_score != null ? `<span class="chip modal-risk-chip ${_isHighRisk(pr.risk_score, pr.risk_label) ? 'cc_' : 'co_'}" style="font-size:13px;padding:5px 14px">${esc(pr.risk_label || '—')} · ${((pr.risk_score || 0) * 100).toFixed(0)}%</span>` : ''}
    ${cs.sim_date ? `<span style="font-family:'Lora',serif;font-style:italic;font-size:11px;color:var(--ink-muted)">Last: ${esc(cs.sim_date)}</span>` : ''}
  </div>` + _buildVitalsHtml(vitals, false);

  const CL = {
    resting_high_hr_days: 'High HR Days', low_spo2_days: 'Low SpO₂ Days', fever_days: 'Fever Days',
    spo2_temp_danger_days: 'SpO₂+Temp Danger', critical_escalation: 'Crit. Escalation',
    activity_decline: 'Activity Decline', critical_ratio: 'Critical Ratio', confidence_trend: 'Conf. Trend',
  };
  const ck = Object.keys(ctx).filter(k => ctx[k] != null && CL[k]);
  if (ck.length) {
    h += '<div class="div"></div><div style="font-family:\'Playfair Display\',serif;font-size:13px;font-weight:700;color:var(--ink);margin-bottom:10px">Context Metrics</div><div class="ctx">';
    ck.forEach(k => {
      const v = ctx[k];
      const sv = v && v.severity ? 'sv-' + esc(v.severity[0]) : '';
      h += `<div class="cc2"><div class="lbl">${esc(CL[k])}</div><div class="val ${sv}">${esc(v && v.value != null ? v.value : v)}</div></div>`;
    });
    h += '</div>';
  }

  h += _buildRiskCardHtml(pr, `Model: ${pr?.model || 'Hearth Model'} · ${pr?.sim_date || 'stored'}`);
  const hist = d.history || [];
  h += _buildTrajectoryHtml(hist, 'Days');
  h += _buildTimelineHtml(hist, false);
  document.getElementById('m-body').innerHTML = h;
  if (hist.length > 2) setTimeout(() => _drawPatientTrendChart(hist), 50);
}

// Auth flow
async function checkAuth() {
  try {
    const res = await ft('/api/auth_status');
    if (res.logged_in) {
      currentRole = res.role;
      currentUserDisp = res.display_name || res.username || 'Admin';
      document.getElementById('auth-view').style.display = 'none';
      document.getElementById('wrap').style.display = 'block';
      document.getElementById('pg-title').textContent = 'Hello, ' + currentUserDisp;
      const aPan = document.getElementById('admin-assignment-panel');
      const gPan = document.getElementById('guardian-system-panel');
      if (currentRole === 'admin') {
        if (aPan) aPan.style.display = 'block';
        if (gPan) gPan.style.display = 'none';
        const gRes = await ft('/api/guardians');
        if (Array.isArray(gRes)) _gUsers = gRes;
      } else {
        if (aPan) aPan.style.display = 'none';
        if (gPan) gPan.style.display = 'block';
        _gUsers = [];
        const setHdr = document.getElementById('g-setting-header');
        if (setHdr) setHdr.textContent = `Settings for ${currentUserDisp}`;
        const dispBtn = document.getElementById('g-display-name');
        if (dispBtn) dispBtn.textContent = 'Change Name';
      }
      loadOv();
    } else {
      currentRole = null; PTS = []; ALS = []; _ov_pred_map = {}; _gUsers = [];
      closeModal();
      document.getElementById('auth-view').style.display = 'flex';
      document.getElementById('wrap').style.display = 'none';
    }
  } catch (e) { console.error(e); }
}

function toggleAuthMode() {
  isSignup = !isSignup;
  document.getElementById('auth-subtitle').textContent = isSignup ? 'Create a Guardian account' : 'Login to your account';
  document.getElementById('auth-main-btn').textContent = isSignup ? 'Sign Up' : 'Login';
  document.getElementById('auth-main-btn').onclick = isSignup ? doSignup : doLogin;
  document.getElementById('auth-toggle-link').textContent = isSignup ? 'Already have an account? Login' : 'Create an account (Signup)';
  document.getElementById('auth-msg').textContent = '';
}

async function _authReq(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || 'Request failed');
  return data;
}

async function doLogin() {
  const u = document.getElementById('auth-user').value;
  const p = document.getElementById('auth-pass').value;
  try {
    if (_logoutCtrl) { _logoutCtrl.abort(); _logoutCtrl = null; }
    await _authReq('/api/login', { username: u, password: p });
    await checkAuth();
  } catch (e) { document.getElementById('auth-msg').textContent = e.message; }
}

async function doSignup() {
  const u = document.getElementById('auth-user').value;
  const p = document.getElementById('auth-pass').value;
  try {
    await _authReq('/api/signup', { username: u, password: p, role: 'guardian' });
    document.getElementById('auth-msg').style.color = 'var(--teal)';
    document.getElementById('auth-msg').textContent = 'Account created. Logging in…';
    setTimeout(doLogin, 1000);
  } catch (e) {
    document.getElementById('auth-msg').style.color = 'var(--rose)';
    document.getElementById('auth-msg').textContent = e.message;
  }
}

async function doAdminDemo() {
  if (_adminBusy) return;
  _adminBusy = true;
  document.getElementById('auth-msg').textContent = '';
  try {
    if (_logoutCtrl) { _logoutCtrl.abort(); _logoutCtrl = null; }
    await _authReq('/api/login', { username: 'admin', password: 'adminpassword' });
    await checkAuth();
  } catch (e) {
    document.getElementById('auth-msg').textContent = e.message;
  } finally {
    _adminBusy = false;
  }
}

async function doLogout() {
  currentRole = null;
  PTS = [];
  ALS = [];
  _ov_pred_map = {};
  _gUsers = [];
  closeModal();
  _logoutCtrl = new AbortController();
  try {
    await fetch('/api/logout', { method: 'POST', signal: _logoutCtrl.signal });
  } catch {}
  document.getElementById('auth-user').value = '';
  document.getElementById('auth-pass').value = '';
  document.getElementById('auth-msg').textContent = '';
  const av = document.getElementById('auth-view');
  av.classList.remove('fade-in');
  av.style.display = 'flex';
  document.getElementById('wrap').style.display = 'none';
  requestAnimationFrame(() => av.classList.add('fade-in'));
}

// Prompt dialog
let _promptResolve = null;
function showPrompt(title, desc, currentVal) {
  return new Promise(resolve => {
    _promptResolve = resolve;
    document.getElementById('prompt-title').textContent = title || 'Edit';
    document.getElementById('prompt-desc').textContent = desc || '';
    const inp = document.getElementById('prompt-input');
    inp.value = currentVal || '';
    document.getElementById('prompt-ov').classList.add('open');
    setTimeout(() => inp.focus(), 50);
  });
}
function closePrompt() {
  document.getElementById('prompt-ov').classList.remove('open');
  if (_promptResolve) _promptResolve(null);
  _promptResolve = null;
}
function submitPrompt() {
  const val = document.getElementById('prompt-input').value;
  document.getElementById('prompt-ov').classList.remove('open');
  if (_promptResolve) _promptResolve(val);
  _promptResolve = null;
}

async function assignPatient() {
  const txt = document.getElementById('assign-guser-txt');
  if (txt) document.getElementById('assign-guser').value = txt.value.trim();
  const g = document.getElementById('assign-guser').value;
  const p = document.getElementById('assign-pid').value;
  try {
    const res = await _authReq('/api/assign_patient', { guardian_username: g, patient_id: p });
    document.getElementById('assign-msg').style.color = 'var(--teal)';
    document.getElementById('assign-msg').textContent = res.message;
  } catch (e) {
    document.getElementById('assign-msg').style.color = 'var(--rose)';
    document.getElementById('assign-msg').textContent = e.message;
  }
}

// DOM-safe autocomplete dropdown
function _acBuildItem(text, q, isFocused, onPick) {
  const el = document.createElement('div');
  el.className = 'ac-item' + (isFocused ? ' focused' : '');
  const idx = text.toLowerCase().indexOf(q.toLowerCase());
  if (idx >= 0 && q.length > 0) {
    if (idx > 0) el.appendChild(document.createTextNode(text.slice(0, idx)));
    const mk = document.createElement('mark');
    mk.textContent = text.slice(idx, idx + q.length);
    el.appendChild(mk);
    if (idx + q.length < text.length) el.appendChild(document.createTextNode(text.slice(idx + q.length)));
  } else {
    el.textContent = text;
  }
  el.addEventListener('mousedown', () => onPick(text));
  return el;
}

function _acShow(inp, drop, items) {
  drop.textContent = '';
  items.forEach(el => drop.appendChild(el));
  const r = inp.getBoundingClientRect();
  drop.style.top = (r.bottom + 4) + 'px';
  drop.style.left = r.left + 'px';
  drop.style.width = Math.max(r.width, 180) + 'px';
  drop.style.display = 'block';
  drop.classList.add('open');
  const wrap = inp.closest('.ac-wrap');
  if (wrap) wrap.classList.add('ac-open');
  requestAnimationFrame(() => {
    const dr = drop.getBoundingClientRect();
    if (dr.bottom > window.innerHeight - 8) drop.style.top = (r.top - dr.height - 4) + 'px';
  });
}

function _acPt(inp) {
  const q = inp.value.trim(), drop = document.getElementById('pt-ac');
  if (!q || !PTS.length) { _acHide('pt-ac'); return; }
  const matches = PTS.map(p => String(p.patient_id)).filter(id => id.startsWith(q)).slice(0, 10);
  if (!matches.length) { _acHide('pt-ac'); return; }
  _acShow(inp, drop, matches.map((id, i) => _acBuildItem(id, q, i === 0, _acPickPt)));
}
function _acPickPt(id) { document.getElementById('g-search').value = id; _acHide('pt-ac'); openModal(parseInt(id, 10)); }

function _acPid(inp) {
  const q = inp.value.trim(), drop = document.getElementById('pid-ac');
  if (!q || !PTS.length) { _acHide('pid-ac'); return; }
  const matches = PTS.map(p => String(p.patient_id)).filter(id => id.startsWith(q)).slice(0, 10);
  if (!matches.length) { _acHide('pid-ac'); return; }
  _acShow(inp, drop, matches.map((id, i) => _acBuildItem(id, q, i === 0, _acPickPid)));
}
function _acPickPid(id) { document.getElementById('assign-pid').value = id; _acHide('pid-ac'); }

function _acGuser(inp) {
  const q = inp.value.trim(), drop = document.getElementById('guser-ac');
  if (!q || !_gUsers.length) { _acHide('guser-ac'); return; }
  const matches = _gUsers.filter(u => u.toLowerCase().includes(q.toLowerCase())).slice(0, 10);
  if (!matches.length) { _acHide('guser-ac'); return; }
  _acShow(inp, drop, matches.map((u, i) => _acBuildItem(u, q, i === 0, _acPickGuser)));
}
function _acPickGuser(u) {
  document.getElementById('assign-guser-txt').value = u;
  document.getElementById('assign-guser').value = u;
  _acHide('guser-ac');
}
function _acHide(id) {
  const d = document.getElementById(id);
  if (!d) return;
  d.style.display = 'none';
  d.classList.remove('open');
  const w = d.closest('.ac-wrap');
  if (w) w.classList.remove('ac-open');
}
function _acKey(e, dropId) {
  const drop = document.getElementById(dropId);
  if (!drop || drop.style.display === 'none') return;
  const items = [...drop.querySelectorAll('.ac-item')];
  const focused = drop.querySelector('.ac-item.focused');
  const idx = items.indexOf(focused);
  if (e.key === 'ArrowDown') { e.preventDefault(); const next = items[(idx + 1) % items.length]; items.forEach(i => i.classList.remove('focused')); next.classList.add('focused'); }
  else if (e.key === 'ArrowUp') { e.preventDefault(); const prev = items[(idx - 1 + items.length) % items.length]; items.forEach(i => i.classList.remove('focused')); prev.classList.add('focused'); }
  else if (e.key === 'Enter' && focused) { e.preventDefault(); focused.dispatchEvent(new MouseEvent('mousedown')); }
  else if (e.key === 'Escape') _acHide(dropId);
}

async function editGuardianName() {
  const n = await showPrompt('Edit Profile Name', 'Enter a new display name:', currentUserDisp);
  if (n && n.trim()) {
    try {
      await _authReq('/api/update_name', { display_name: n.trim() });
      showToast('Profile name updated successfully.');
      checkAuth();
    } catch (e) { showToast('Error: ' + e.message); }
  }
}

// Model training help dialog (covers both Stage-1 and Stage-2 via train_colab.py)
function openTrainingHelp() {
  const platform = navigator.userAgentData?.platform || navigator.platform || navigator.userAgent;
  const windows = /win/i.test(platform);
  const name = windows ? 'Windows' : /mac/i.test(platform) ? 'macOS' : /linux/i.test(platform) ? 'Linux' : 'your terminal';
  document.getElementById('training-help-platform').textContent = 'Commands for ' + name;
  document.getElementById('training-help-shell').textContent = windows ? 'PowerShell' : 'Terminal';
  document.getElementById('training-train-command').textContent =
    'python train_colab.py --stage both --sensor-db data/hearth_sensor.db --reuse-db --install';
  const dialog = document.getElementById('training-help');
  if (!dialog.open) dialog.showModal();
}

let trainingHelpCloseTimer = null;
function finishClosingTrainingHelp() {
  clearTimeout(trainingHelpCloseTimer);
  trainingHelpCloseTimer = null;
  const dialog = document.getElementById('training-help');
  if (dialog.open) dialog.close();
  dialog.classList.remove('is-closing');
}
function closeTrainingHelp() {
  const dialog = document.getElementById('training-help');
  if (!dialog.open || dialog.classList.contains('is-closing')) return;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { finishClosingTrainingHelp(); return; }
  dialog.classList.add('is-closing');
  trainingHelpCloseTimer = setTimeout(finishClosingTrainingHelp, 240);
}
function trainingHelpBackdrop(event) {
  const dialog = document.getElementById('training-help');
  if (event.target !== dialog) return;
  const r = dialog.getBoundingClientRect();
  if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) closeTrainingHelp();
}
async function copyTrainingCommand(id, button) {
  try {
    await navigator.clipboard.writeText(document.getElementById(id).textContent);
    button.textContent = 'Copied';
    setTimeout(() => { button.textContent = 'Copy'; }, 1400);
  } catch { showToast('Select the command and copy it from the help window.'); }
}

// Bug report
function openBugReport() { document.getElementById('bugreport-input').value = ''; document.getElementById('bugreport-ov').classList.add('open'); }
function closeBugReport() { document.getElementById('bugreport-ov').classList.remove('open'); }
function submitBugReport() {
  const txt = (document.getElementById('bugreport-input').value || '').trim();
  if (!txt) { showToast('Please describe the issue before submitting.'); return; }
  closeBugReport();
  showToast('Bug report sent to Admin. Thank you!');
}

// Guarded active-tab poll loop (pauses when tab is hidden)
async function _pollLoop() {
  if (!document.hidden && currentRole && !_pollBusy) {
    _pollBusy = true;
    try {
      const pg = document.querySelector('.nav-link.active')?.dataset.page;
      if (pg === 'overview' || openModalPid !== null) {
        await loadOv();
      } else if (pg === 'live') {
        await loadLive();
      } else if (IS_LIVE && pg === 'patients') {
        await loadPts();
      } else if (IS_LIVE && pg === 'alerts') {
        await loadAlerts();
      }
    } finally {
      _pollBusy = false;
    }
  }
  setTimeout(_pollLoop, 4000);
}

// Boot
document.addEventListener('DOMContentLoaded', () => {
  const promptInput = document.getElementById('prompt-input');
  if (promptInput) {
    promptInput.addEventListener('keydown', e => {
      if (e.key === 'Enter') submitPrompt();
      if (e.key === 'Escape') closePrompt();
    });
  }
  const trainingHelpDialog = document.getElementById('training-help');
  if (trainingHelpDialog) {
    trainingHelpDialog.addEventListener('cancel', event => { event.preventDefault(); closeTrainingHelp(); });
    trainingHelpDialog.addEventListener('animationend', event => {
      if (event.target === trainingHelpDialog && event.animationName === 'trainingHelpOut') finishClosingTrainingHelp();
    });
    trainingHelpDialog.addEventListener('close', () => {
      if (trainingHelpDialog.open) return;
      clearTimeout(trainingHelpCloseTimer);
      trainingHelpCloseTimer = null;
      trainingHelpDialog.classList.remove('is-closing');
    });
  }
  checkAuth();
  window.addEventListener('pageshow', e => { if (e.persisted) checkAuth(); });
  setTimeout(_pollLoop, 4000);
});
