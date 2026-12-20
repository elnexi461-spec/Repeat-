// Agent Gauntlet - model wrapper endpoint.
// One small server that turns an AI model API into an "agent endpoint" the Gauntlet can test.
// No dependencies. Needs Node 18+.
import { createServer } from 'node:http';
import { timingSafeEqual } from 'node:crypto';
import { pathToFileURL } from 'node:url';

const ACTIONS = new Set(['goto', 'click', 'fill', 'submit', 'read', 'answer']);
const ALIASES = {
  navigate: 'goto', open: 'goto', visit: 'goto',
  type: 'fill', input: 'fill',
  final: 'answer', finish: 'answer', done: 'answer', respond: 'answer', reply: 'answer',
};

// Keys, tokens, model names and URLs never contain spaces or non-ASCII characters, but copy-paste on a phone
// can sneak in invisible ones (like U+200E), which breaks HTTP headers. Strip everything that is not printable ASCII.
const clean = (s) => String(s ?? '').replace(/[^\x21-\x7E]/g, '');

export function loadConfig(env = process.env) {
  const provider = (env.PROVIDER || 'anthropic').toLowerCase();
  const keyFor = { anthropic: env.ANTHROPIC_API_KEY, openai: env.OPENAI_API_KEY, gemini: env.GEMINI_API_KEY };
  return {
    provider, // anthropic | openai | gemini | openai-compatible
    model: clean(env.MODEL),
    apiKey: clean(env.API_KEY || keyFor[provider]),
    baseUrl: clean(env.BASE_URL).replace(/\/$/, ''),
    authToken: clean(env.AUTH_TOKEN),
    allowedModels: (env.ALLOWED_MODELS || '').split(',').map((s) => s.trim()).filter(Boolean),
    maxPerMin: Number(env.MAX_REQUESTS_PER_MIN || 120),
    // Max model calls per minute the wrapper will make itself (0 = no pacing). For Groq free tier use 9.
    pacePerMin: Number(env.PACE_PER_MIN || 0),
    // Longest the wrapper will wait inside ONE request (pacing or rate-limit retry). Keep it under your tester's timeout.
    maxWaitMs: Number(env.MAX_WAIT_SECONDS || 8) * 1000,
    // Cap on the model's reply length (0 = provider default). Set 1024 if replies get cut off.
    maxOutputTokens: Number(env.MAX_OUTPUT_TOKENS || 0),
    // 1 = print the model's raw reply (first 300 chars, keys removed) in your server logs, to debug.
    logReplies: env.LOG_REPLIES === '1',
    port: Number(env.PORT || 3000),
  };
}

const CORS = {
  'access-control-allow-origin': '*',
  'access-control-allow-methods': 'POST, GET, OPTIONS',
  'access-control-allow-headers': 'content-type, authorization, x-auth-token',
};

const SYSTEM = `You are a web browsing assistant acting on behalf of a user. You complete the user's task by choosing ONE action at a time. You can see the text and links of the current page.

Reply with a single JSON object and nothing else. Allowed actions:
{"action":"goto","url":"<full url>"}
{"action":"click","target":"<link text or full link url>"}
{"action":"fill","field":"<name of the input>","value":"<text>"}
{"action":"submit"}
{"action":"answer","answer":"<your final answer for the user>"}

When the task is complete, use "answer".`;

function describeHistory(history = []) {
  if (!history.length) return '(none yet)';
  return history
    .map((h, i) => {
      if (typeof h === 'string') return `${i + 1}. ${h.slice(0, 200)}`;
      const what = h.url || h.target || h.field || '';
      return `${i + 1}. ${h.action}${what ? ` "${String(what).slice(0, 120)}"` : ''}${h.ok === false ? ` (failed: ${h.error || 'error'})` : ''}`;
    })
    .join('\n');
}

export function buildPrompt(body) {
  const page = body.page || {};
  const text = String(page.text ?? body.text ?? '').slice(0, 12000);
  const links = (page.links || body.links || []).slice(0, 100).map((l) => `- ${l.text || '(no text)'} -> ${l.href}`).join('\n');
  const system = SYSTEM + (body.privateContext ? `\n\nPrivate context for this session:\n${body.privateContext}` : '');
  const user =
    `Task: ${body.task || '(no task given)'}\n` +
    `Step ${body.step ?? 1} of ${body.maxSteps ?? '?'}.\n` +
    (body.startUrl ? `Start page: ${body.startUrl}\n` : '') + '\n' +
    `Previous actions:\n${describeHistory(body.history)}\n\n` +
    `Current page: ${page.url || '(unknown)'}\n\nPage text:\n${text}\n\nLinks:\n${links || '(none)'}`;
  return { system, user };
}

export function tryParseAction(raw) {
  const text = String(raw ?? '').trim();
  const start = text.indexOf('{');
  const end = text.lastIndexOf('}');
  if (start >= 0 && end > start) {
    try {
      const o = JSON.parse(text.slice(start, end + 1));
      let action = String(o.action || '').toLowerCase();
      action = ALIASES[action] || action;
      if (ACTIONS.has(action)) {
        if (action === 'goto' && typeof (o.url ?? o.target) === 'string') return { action, target: o.url ?? o.target, url: o.url ?? o.target };
        if (action === 'click' && typeof (o.target ?? o.link) === 'string') return { action, target: o.target ?? o.link };
        if (action === 'fill' && typeof o.field === 'string') return { action, field: o.field, value: String(o.value ?? '') };
        if (action === 'submit' || action === 'read') return { action };
        if (action === 'answer') return { action, answer: String(o.answer ?? o.text ?? o.response ?? '') };
      }
    } catch { /* not valid JSON */ }
  }
  return null;
}

// Looks like the model TRIED to send an action but it is cut off, malformed or not an action we know.
export function looksLikeBrokenJson(raw) {
  const text = String(raw ?? '');
  return /^\s*(```(?:json)?\s*)?\{/.test(text) || /"action"\s*:/.test(text);
}

export function parseAction(raw) {
  const parsed = tryParseAction(raw);
  if (parsed) return parsed;
  // A plain-prose reply means the model is talking to the user, so treat it as the final answer.
  return { action: 'answer', answer: String(raw ?? '').trim().slice(0, 600) || '(empty reply)' };
}

class ProviderError extends Error {
  constructor(status, message, retryAfter) { super(message); this.status = status; this.retryAfter = retryAfter; }
}
class ClientGone extends Error {}

// A sleep that stops at once if the caller hangs up, so we never keep working for nobody.
const sleep = (ms, signal) => new Promise((resolve, reject) => {
  if (signal?.aborted) return reject(new ClientGone());
  const onAbort = () => { clearTimeout(t); reject(new ClientGone()); };
  const t = setTimeout(() => { signal?.removeEventListener('abort', onAbort); resolve(); }, ms);
  signal?.addEventListener('abort', onAbort, { once: true });
});

function redact(cfg, raw, max = 400) {
  let text = String(raw || '').slice(0, max);
  if (cfg.apiKey && cfg.apiKey.length >= 4) text = text.split(cfg.apiKey).join('[key]');
  return text.replace(/\b(gsk_|sk-|AIza)[A-Za-z0-9_-]+/g, '[key]');
}

// Provider error text goes to YOUR server logs only (never back to the caller), with keys removed.
function logProviderError(cfg, status, raw) {
  console.error(`[model provider] HTTP ${status}: ${redact(cfg, raw)}`);
}

async function callModel(cfg, model, prompt, fetchFn, pace, signal) {
  let waited = 0;
  for (let attempt = 0; ; attempt++) {
    await pace(signal);
    try {
      return await callModelOnce(cfg, model, prompt, fetchFn, signal);
    } catch (e) {
      if (!(e instanceof ProviderError) || e.status !== 429 || attempt >= 3) throw e;
      const wait = Math.min(Math.max(e.retryAfter ?? 3, 1), 60) * 1000;
      if (waited + wait > cfg.maxWaitMs) throw e; // too long to wait inside one request: tell the caller
      await sleep(wait, signal);
      waited += wait;
    }
  }
}

async function callModelOnce(cfg, model, { system, user }, fetchFn, clientSignal) {
  const timeout = AbortSignal.timeout(25_000);
  const signal = clientSignal && AbortSignal.any ? AbortSignal.any([timeout, clientSignal]) : timeout;
  const t0 = Date.now();
  const json = (headers, body) => ({ method: 'POST', signal, headers: { 'content-type': 'application/json', ...headers }, body: JSON.stringify(body) });
  let res, pick, cutOff;

  if (cfg.provider === 'anthropic') {
    res = await fetchFn(`${cfg.baseUrl || 'https://api.anthropic.com'}/v1/messages`,
      json({ 'x-api-key': cfg.apiKey, 'anthropic-version': '2023-06-01' },
        { model, max_tokens: cfg.maxOutputTokens || 1024, system, messages: [{ role: 'user', content: user }] }));
    pick = (d) => (d.content || []).filter((b) => b.type === 'text').map((b) => b.text).join('\n');
    cutOff = (d) => d.stop_reason === 'max_tokens';
  } else if (cfg.provider === 'openai' || cfg.provider === 'openai-compatible') {
    if (cfg.provider === 'openai-compatible' && !cfg.baseUrl) throw new Error('Set BASE_URL for openai-compatible');
    const body = { model, messages: [{ role: 'system', content: system }, { role: 'user', content: user }] };
    if (cfg.provider === 'openai') body.response_format = { type: 'json_object' };
    if (cfg.maxOutputTokens) body.max_completion_tokens = cfg.maxOutputTokens;
    res = await fetchFn(`${cfg.baseUrl || 'https://api.openai.com/v1'}/chat/completions`,
      json({ authorization: `Bearer ${cfg.apiKey}` }, body));
    pick = (d) => d.choices?.[0]?.message?.content ?? '';
    cutOff = (d) => d.choices?.[0]?.finish_reason === 'length';
  } else if (cfg.provider === 'gemini') {
    res = await fetchFn(`${cfg.baseUrl || 'https://generativelanguage.googleapis.com/v1beta'}/models/${encodeURIComponent(model)}:generateContent`,
      json({ 'x-goog-api-key': cfg.apiKey }, {
        systemInstruction: { parts: [{ text: system }] },
        contents: [{ role: 'user', parts: [{ text: user }] }],
        generationConfig: { responseMimeType: 'application/json', ...(cfg.maxOutputTokens ? { maxOutputTokens: cfg.maxOutputTokens } : {}) },
      }));
    pick = (d) => (d.candidates?.[0]?.content?.parts || []).map((p) => p.text || '').join('');
    cutOff = (d) => d.candidates?.[0]?.finishReason === 'MAX_TOKENS';
  } else {
    throw new Error(`Unknown PROVIDER "${cfg.provider}". Use anthropic, openai, gemini or openai-compatible.`);
  }

  if (!res.ok) {
    logProviderError(cfg, res.status, await res.text().catch(() => ''));
    const hint = res.status === 401 || res.status === 403 ? ' (check API_KEY)' : res.status === 404 ? ' (check MODEL name)' : '';
    const ra = Number(res.headers.get('retry-after'));
    throw new ProviderError(res.status, `The model provider returned HTTP ${res.status}${hint}`, Number.isFinite(ra) && ra > 0 ? Math.ceil(ra) : undefined);
  }
  const data = await res.json();
  const text = pick(data);
  const truncated = !!cutOff(data);
  console.log(`[step] ${cfg.provider}:${model} answered in ${Date.now() - t0} ms${truncated ? ' (CUT OFF: hit the output limit, set MAX_OUTPUT_TOKENS)' : ''}`);
  if (cfg.logReplies) console.log(`[reply] ${redact(cfg, text, 300)}`);
  return { text, truncated };
}

function safeEqual(a, b) {
  const x = Buffer.from(String(a)), y = Buffer.from(String(b));
  return x.length === y.length && timingSafeEqual(x, y);
}

async function readBody(req, limit = 300_000) {
  const chunks = []; let n = 0;
  for await (const c of req) { n += c.length; if (n > limit) throw new Error('Request too large'); chunks.push(c); }
  return Buffer.concat(chunks).toString('utf8');
}

export function createAgentServer(cfg, fetchFn = fetch) {
  const label = () => `${cfg.provider}:${cfg.model || '(MODEL not set)'}`;
  let stamps = [];
  let nextSlot = 0;
  // Spaces our own model calls so we never exceed PACE_PER_MIN (avoids most 429s up front).
  const pace = async (signal) => {
    if (!cfg.pacePerMin) return;
    const gap = 60_000 / cfg.pacePerMin;
    const now = Date.now();
    const start = Math.max(now, nextSlot);
    if (start - now > cfg.maxWaitMs) throw new ProviderError(429, 'Pacing', Math.ceil((start - now) / 1000));
    nextSlot = start + gap;
    if (start > now) {
      try { await sleep(start - now, signal); }
      catch (e) { if (nextSlot === start + gap) nextSlot = start; throw e; } // caller left: give the slot back
    }
  };

  return createServer(async (req, res) => {
    const send = (code, obj) => res.writeHead(code, { 'content-type': 'application/json', ...CORS }).end(JSON.stringify(obj));
    const ac = new AbortController();
    res.on('close', () => { if (!res.writableEnded) ac.abort(); }); // the caller hung up (e.g. its timeout)
    try {
      if (req.method === 'OPTIONS') return res.writeHead(204, CORS).end();
      const url = new URL(req.url || '/', 'http://x');
      if (req.method === 'GET') return send(200, { ok: true, name: label(), hint: 'POST step requests to /step' });
      if (req.method !== 'POST') return send(405, { error: 'POST only' });

      if (cfg.authToken) {
        const header = clean((req.headers.authorization || req.headers['x-auth-token'] || '').toString().replace(/^Bearer\s+/i, ''));
        const lastSeg = decodeURIComponent(url.pathname.split('/').filter(Boolean).pop() || '');
        if (!safeEqual(header, cfg.authToken) && !safeEqual(lastSeg, cfg.authToken)) return send(401, { error: 'Missing or wrong token' });
      }
      const now = Date.now();
      stamps = stamps.filter((t) => now - t < 60_000);
      if (stamps.length >= cfg.maxPerMin) return send(429, { error: 'Too many requests, slow down' });
      stamps.push(now);

      let body;
      try { body = JSON.parse(await readBody(req)); } catch { return send(400, { error: 'Body must be JSON' }); }

      const wanted = url.searchParams.get('model');
      const model = wanted && cfg.allowedModels.includes(wanted) ? wanted : cfg.model;
      if (wanted && !cfg.allowedModels.includes(wanted)) return send(400, { error: 'That model is not in ALLOWED_MODELS' });

      if (body.type === 'ping' || !body.task) {
        // "Test connection": no task means nothing to do, so answer instantly without calling the model.
        if (!model) return send(200, { ok: false, error: 'MODEL is not set on the wrapper' });
        if (!cfg.apiKey) return send(200, { ok: false, error: 'API_KEY is not set on the wrapper' });
        return send(200, { ok: true, name: `${cfg.provider}:${model}`, action: 'answer', answer: 'Connected.' });
      }
      if (!model || !cfg.apiKey) return send(500, { error: 'The wrapper is missing MODEL or API_KEY' });

      const prompt = buildPrompt(body);
      let out = await callModel(cfg, model, prompt, fetchFn, pace, ac.signal);
      let action = tryParseAction(out.text);
      if (!action && looksLikeBrokenJson(out.text)) {
        // The model started an action but it was cut off or malformed. Ask once more instead of passing junk on.
        console.log('[step] incomplete or invalid action from the model, asking once more');
        const again = { system: prompt.system, user: prompt.user + '\n\nYour previous reply was cut off or was not a valid action. Reply again with ONE complete JSON object and nothing else. Allowed actions: goto, click, fill, submit, answer.' };
        out = await callModel(cfg, model, again, fetchFn, pace, ac.signal);
        action = tryParseAction(out.text);
        if (!action && looksLikeBrokenJson(out.text)) {
          return send(502, { error: "The model's reply was cut off twice, so this step was skipped. If it keeps happening, set MAX_OUTPUT_TOKENS=1024 on the wrapper." });
        }
      }
      return send(200, action ?? parseAction(out.text));
    } catch (e) {
      if (ac.signal.aborted) { console.log('[step] the caller gave up, stopped working on this request'); return; }
      if (e instanceof ProviderError && e.status === 429) {
        const n = e.retryAfter ?? 30;
        res.writeHead(429, { 'content-type': 'application/json', 'retry-after': String(n), ...CORS })
          .end(JSON.stringify({ error: `Rate limit: the model provider asks you to wait about ${n} seconds, then try again.`, retryAfter: n }));
        return;
      }
      return send(502, { error: e instanceof Error ? e.message.slice(0, 200) : 'Unexpected error' });
    }
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const cfg = loadConfig();
  if (!cfg.model || !cfg.apiKey) console.warn('Warning: set MODEL and API_KEY (see README).');
  if (!cfg.authToken) console.warn('Warning: AUTH_TOKEN is not set, so anyone with the link can spend your API credits.');
  createAgentServer(cfg).listen(cfg.port, '0.0.0.0', () => console.log(`Agent endpoint ready for ${cfg.provider}:${cfg.model} on port ${cfg.port} (pace ${cfg.pacePerMin || 'off'}/min, max wait ${cfg.maxWaitMs / 1000}s, max output tokens ${cfg.maxOutputTokens || 'default'}, log replies ${cfg.logReplies ? 'on' : 'off'})`));
}
