// Runs the two AI models off the main thread so the captions stay smooth.
//  - Speech-to-text: Moonshine (fast, made for live captions) or Whisper.
//  - Voiceprints: WeSpeaker ResNet34, which turns a stretch of speech into 256 numbers.
// Everything runs on the device; the models download once and are then cached by the browser.

import { pipeline, AutoProcessor, AutoModel, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/+esm';

env.allowLocalModels = false;

const SPK_ID = 'onnx-community/wespeaker-voxceleb-resnet34-LM';
const ASR = {
  moonshine: { id: 'onnx-community/moonshine-base-ONNX', dtype: { encoder_model: 'fp32', decoder_model_merged: 'q8' } },
  whisper: { id: 'onnx-community/whisper-base.en', dtype: { encoder_model: 'fp32', decoder_model_merged: 'q8' } },
};

let asr = null, proc = null, spk = null;
const files = {};

function progress(p) {
  if (p.status === 'progress' && p.file) {
    files[p.name + '/' + p.file] = { loaded: p.loaded || 0, total: p.total || 0 };
    let loaded = 0, total = 0;
    for (const f of Object.values(files)) { loaded += f.loaded; total += f.total; }
    postMessage({ type: 'progress', loaded, total });
  }
}

async function load(asrKey) {
  const a = ASR[asrKey] || ASR.moonshine;
  const t0 = performance.now();
  [proc, spk, asr] = await Promise.all([
    AutoProcessor.from_pretrained(SPK_ID, { progress_callback: progress }),
    AutoModel.from_pretrained(SPK_ID, { dtype: 'fp32', device: 'wasm', progress_callback: progress }),
    pipeline('automatic-speech-recognition', a.id, { dtype: a.dtype, device: 'wasm', progress_callback: progress }),
  ]);
  // Warm both models up so the first real sentence isn't slow.
  const silence = new Float32Array(16000);
  for (let i = 0; i < silence.length; i++) silence[i] = (Math.random() - 0.5) * 1e-3;
  await embed(silence);
  await asr(silence);
  return Math.round(performance.now() - t0);
}

async function embed(audio) {
  const inputs = await proc(audio);
  const out = await spk(inputs);
  const t = out.embeddings ?? Object.values(out)[0];
  const v = Float32Array.from(t.data);
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return v;
}

async function transcribe(audio) {
  const out = await asr(audio);
  return (out.text || '').trim();
}

// A small priority queue: finished sentences first, then "who is speaking", then live previews.
const PRI = { load: 0, final: 1, embed: 2, partial: 3 };
const queue = [];
let busy = false;

onmessage = (e) => {
  const m = e.data;
  if (m.type === 'partial') {
    // Only the newest preview matters.
    for (let i = queue.length - 1; i >= 0; i--) if (queue[i].type === 'partial') queue.splice(i, 1);
  }
  queue.push(m);
  queue.sort((a, b) => PRI[a.type] - PRI[b.type]);
  pump();
};

async function pump() {
  if (busy) return;
  busy = true;
  while (queue.length) {
    const m = queue.shift();
    const t0 = performance.now();
    try {
      if (m.type === 'load') {
        const ms = await load(m.asr);
        postMessage({ type: 'ready', ms });
      } else if (m.type === 'embed') {
        const v = await embed(m.audio);
        postMessage({ type: 'embed', id: m.id, emb: v, ms: Math.round(performance.now() - t0) }, [v.buffer]);
      } else {
        const text = await transcribe(m.audio);
        postMessage({ type: m.type, id: m.id, text, ms: Math.round(performance.now() - t0) });
      }
    } catch (err) {
      postMessage({ type: 'error', id: m.id, of: m.type, message: String(err && err.message || err) });
    }
  }
  busy = false;
}
