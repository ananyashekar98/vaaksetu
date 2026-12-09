'use strict';
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...opts });
  if (!res.ok) {
    let msg = res.statusText;
    try { const j = await res.json(); msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch (_) {}
    throw new Error(msg);
  }
  return res.status === 204 ? null : res.json();
}

let toastTimer;
function toast(msg) {
  const t = $('#toast');
  t.textContent = msg; t.classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('show'), 2600);
}

/* ------------------------------------------------------------------ tabs */
document.querySelectorAll('.tab').forEach((b) => b.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x === b));
  document.querySelectorAll('.panel').forEach((p) => p.classList.toggle('active', p.id === b.dataset.tab));
  if (b.dataset.tab === 'history') loadHistory();
}));

/* ---------------------------------------------------------------- health */
async function pollHealth() {
  const el = $('#health');
  try {
    const h = await api('/api/health');
    el.textContent = h.model_ready ? `Whisper ${h.model} ready` : `loading ${h.model} model…`;
    el.className = 'pill ' + (h.model_ready ? 'ok' : 'warn');
    if (!h.model_ready) setTimeout(pollHealth, 2500);
  } catch (_) { el.textContent = 'server offline'; el.className = 'pill'; setTimeout(pollHealth, 4000); }
}
pollHealth();

/* ------------------------------------------------------------- live mode */
let ws, ctx, stream, node, analyser, raf, startedAt = 0, running = false, flushResolve = null;
let lines = [];       // committed utterances: {text, language}
let partial = '';     // interim text for the utterance in progress

function setStatus(t) { $('#status').textContent = t; }

function renderTranscript() {
  const box = $('#transcript');
  if (!lines.length && !partial) {
    box.innerHTML = '<span class="muted">Your words will appear here as you speak…</span>'; return;
  }
  box.innerHTML = lines.map((l) => `<p class="line"><span class="badge">${esc(l.language)}</span>${esc(l.text)}</p>`).join('')
    + (partial ? `<p class="line partial">${esc(partial)}</p>` : '');
  box.scrollTop = box.scrollHeight;
}

function onMessage(ev) {
  const m = JSON.parse(ev.data);
  if (m.type === 'partial') { partial = m.text; renderTranscript(); }
  else if (m.type === 'final') { lines.push({ text: m.text, language: m.language }); partial = ''; renderTranscript(); }
  else if (m.type === 'clear') { partial = ''; renderTranscript(); }
  else if (m.type === 'flushed') { if (flushResolve) { flushResolve(); flushResolve = null; } }
  else if (m.type === 'error') { toast('Transcription error: ' + m.message); }
}

function drawLevel() {
  if (!analyser) return;
  const data = new Uint8Array(analyser.fftSize);
  analyser.getByteTimeDomainData(data);
  let peak = 0;
  for (const v of data) peak = Math.max(peak, Math.abs(v - 128));
  $('#level').style.width = Math.min(100, (peak / 128) * 220) + '%';
  raf = requestAnimationFrame(drawLevel);
}

async function start() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
  } catch (_) { toast('Microphone permission denied'); return; }

  try {
    ctx = new AudioContext({ sampleRate: 16000 });
    await ctx.audioWorklet.addModule('/worklet.js');
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(`${proto}://${location.host}/ws/transcribe`);
    ws.binaryType = 'arraybuffer';
    await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = () => reject(new Error('socket')); });
  } catch (e) {
    stream.getTracks().forEach((t) => t.stop());
    toast('Could not start: ' + e.message); return;
  }
  ws.onmessage = onMessage;
  ws.onclose = () => { if (running) stop(); };
  ws.send(JSON.stringify({ type: 'config', language: $('#lang').value }));

  const src = ctx.createMediaStreamSource(stream);
  node = new AudioWorkletNode(ctx, 'pcm-processor');
  node.port.onmessage = (e) => { if (ws.readyState === WebSocket.OPEN) ws.send(e.data); };
  analyser = ctx.createAnalyser(); analyser.fftSize = 512;
  src.connect(analyser); src.connect(node); node.connect(ctx.destination); // node outputs silence

  startedAt = Date.now(); running = true;
  $('#mic').classList.add('on'); setStatus('Listening… speak naturally.');
  drawLevel();
}

async function stop() {
  if (!running) return;
  running = false;
  $('#mic').classList.remove('on'); $('#level').style.width = '0';
  cancelAnimationFrame(raf);
  stream.getTracks().forEach((t) => t.stop());
  try { node.disconnect(); } catch (_) {}
  const seconds = (Date.now() - startedAt) / 1000;

  if (ws.readyState === WebSocket.OPEN) {
    setStatus('Finishing last sentence…');
    await new Promise((resolve) => {
      flushResolve = resolve; setTimeout(resolve, 8000);
      ws.send(JSON.stringify({ type: 'flush' }));
    });
    ws.close();
  }
  try { await ctx.close(); } catch (_) {}
  analyser = null;
  setStatus('Stopped.');
  if (lines.length && $('#autosave').checked) await save(seconds);
}

$('#mic').addEventListener('click', () => (running ? stop() : start()));
$('#lang').addEventListener('change', () => {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'config', language: $('#lang').value }));
});

function dominantLanguage() {
  const set = new Set(lines.map((l) => l.language));
  return set.size === 1 ? [...set][0] : 'mixed';
}

async function save(seconds) {
  if (!lines.length) { toast('Nothing to save yet'); return; }
  const secs = typeof seconds === 'number' ? seconds : (startedAt ? (Date.now() - startedAt) / 1000 : 0);
  try {
    await api('/api/transcriptions', {
      method: 'POST',
      body: JSON.stringify({
        title: $('#title').value.trim() || 'Untitled recording',
        text: lines.map((l) => l.text).join(' '),
        language: dominantLanguage(), source: 'live', duration_sec: Math.round(secs * 10) / 10,
      }),
    });
    toast('Saved to history'); lines = []; partial = ''; $('#title').value = ''; renderTranscript();
  } catch (e) { toast('Save failed: ' + e.message); }
}
$('#save').addEventListener('click', () => save());
$('#clear').addEventListener('click', () => { lines = []; partial = ''; renderTranscript(); });
$('#copy').addEventListener('click', async () => {
  const text = lines.map((l) => l.text).join(' ');
  if (!text) return;
  try { await navigator.clipboard.writeText(text); toast('Copied'); } catch (_) { toast('Copy failed'); }
});

/* ------------------------------------------------------- history / CRUD */
const state = { page: 1, size: 8, q: '' };
let searchTimer;

async function loadStats() {
  try {
    const s = await api('/api/stats');
    $('#s-total').textContent = s.total; $('#s-words').textContent = s.words; $('#s-min').textContent = s.minutes;
    $('#s-langs').innerHTML = Object.entries(s.languages).map(([k, v]) => `<span>${esc(k)} · ${v}</span>`).join('') || '<span>—</span>';
  } catch (_) {}
}

async function loadHistory() {
  loadStats();
  const params = new URLSearchParams({ page: state.page, page_size: state.size });
  if (state.q) params.set('q', state.q);
  let data;
  try { data = await api('/api/transcriptions?' + params); } catch (e) { toast(e.message); return; }
  const tbody = $('#rows');
  if (!data.items.length) {
    tbody.innerHTML = '<tr><td colspan="7" class="muted">No transcriptions yet. Record something or add a note.</td></tr>';
  } else {
    tbody.innerHTML = data.items.map((r) => `
      <tr data-id="${r.id}">
        <td>${r.id}</td>
        <td>${esc(r.title)}</td>
        <td class="txt" lang="hi">${esc(r.text.length > 140 ? r.text.slice(0, 140) + '…' : r.text)}</td>
        <td><span class="badge">${esc(r.language)}</span></td>
        <td>${r.word_count}</td>
        <td class="muted">${new Date(r.created_at).toLocaleString()}</td>
        <td class="act">
          <button data-a="copy">Copy</button><button data-a="edit">Edit</button><button data-a="del" class="danger">Delete</button>
        </td>
      </tr>`).join('');
  }
  const pages = Math.max(1, Math.ceil(data.total / data.page_size));
  $('#count').textContent = `${data.total} total`;
  $('#pageno').textContent = `Page ${data.page} / ${pages}`;
  $('#prev').disabled = data.page <= 1; $('#next').disabled = data.page >= pages;
  tbody._items = Object.fromEntries(data.items.map((r) => [r.id, r]));
}

$('#rows').addEventListener('click', async (e) => {
  const btn = e.target.closest('button'); if (!btn) return;
  const id = Number(btn.closest('tr').dataset.id);
  const item = $('#rows')._items[id];
  if (btn.dataset.a === 'edit') openDialog(item);
  else if (btn.dataset.a === 'copy') { try { await navigator.clipboard.writeText(item.text); toast('Copied'); } catch (_) { toast('Copy failed'); } }
  else if (btn.dataset.a === 'del') {
    if (!confirm(`Delete "${item.title}"?`)) return;
    try { await api('/api/transcriptions/' + id, { method: 'DELETE' }); toast('Deleted'); loadHistory(); }
    catch (err) { toast(err.message); }
  }
});

$('#search').addEventListener('input', (e) => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { state.q = e.target.value.trim(); state.page = 1; loadHistory(); }, 250);
});
$('#prev').addEventListener('click', () => { state.page--; loadHistory(); });
$('#next').addEventListener('click', () => { state.page++; loadHistory(); });
$('#export').addEventListener('click', () => { window.location.href = '/api/transcriptions/export.csv'; });

/* dialog for create + update */
let editingId = null;
function openDialog(item) {
  editingId = item ? item.id : null;
  $('#dlg-title').textContent = item ? 'Edit transcription' : 'New note';
  $('#f-title').value = item ? item.title : '';
  $('#f-lang').value = item ? item.language : 'auto';
  $('#f-text').value = item ? item.text : '';
  $('#dlg').showModal();
}
$('#new').addEventListener('click', () => openDialog(null));
$('#f-cancel').addEventListener('click', () => $('#dlg').close());
$('#form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const body = { title: $('#f-title').value.trim() || 'Untitled', language: $('#f-lang').value, text: $('#f-text').value };
  try {
    if (editingId) await api('/api/transcriptions/' + editingId, { method: 'PUT', body: JSON.stringify(body) });
    else await api('/api/transcriptions', { method: 'POST', body: JSON.stringify({ ...body, source: 'manual' }) });
    $('#dlg').close(); toast('Saved'); loadHistory();
  } catch (err) { toast(err.message); }
});

renderTranscript();
