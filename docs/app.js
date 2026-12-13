const EXAMPLES = ['Turn it up a bit', 'Put Netflix on', 'Switch to HDMI 2', 'Subtitles on'];
const READY = 'Tap Speak, then tap Stop when you’re done.';
const MISHEARD = 'If that is not what you said, try again a little slower.';
const $ = (id) => document.getElementById(id);
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.28.3/full/';
let model, ears, recorder;

async function load() {
  const response = await fetch('tv-remote.wasm?v=e292ea160d6e');
  if (!response.ok) throw new Error('Command model unavailable');
  const bytes = await response.arrayBuffer();
  model = (await WebAssembly.instantiate(bytes)).instance.exports;
  model._initialize();
}

function answer(text) {
  const bytes = new TextEncoder().encode(text).slice(0, 500);
  new Uint8Array(model.memory.buffer, model.c38_input(), bytes.length + 1).set([...bytes, 0]);
  const start = performance.now();
  const at = model.c38_run();
  const ms = performance.now() - start;
  const memory = new Uint8Array(model.memory.buffer);
  let end = at;
  while (memory[end]) end++;
  return { reply: new TextDecoder().decode(memory.slice(at, end)), ms };
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// {"action":"volume_up","count":3} reads as "Volume up · ×3"
function label(step) {
  if (!step || typeof step !== 'object') return String(step);
  const { action, ...rest } = step;
  const name = String(action).replace(/_/g, ' ');
  const details = Object.entries(rest)
    .filter(([key, value]) => !(key === 'count' && value === 1))
    .map(([key, value]) => (key === 'count' ? `×${value}` : String(value)));
  return [name.charAt(0).toUpperCase() + name.slice(1), ...details].join(' · ');
}

function actions(reply, heard) {
  const box = element('div', 'actions');
  let steps = null;
  try {
    steps = JSON.parse(reply);
  } catch (error) {
    steps = null;
  }
  if (Array.isArray(steps) && steps.length) {
    steps.forEach((step) => box.append(element('span', 'action', label(step))));
    return box;
  }
  const none = Array.isArray(steps) ? 'Not a TV command.' : 'No clear command.';
  box.append(element('span', 'none', heard ? `${none} ${MISHEARD}` : none));
  return box;
}

function send(text, heard) {
  text = text.trim();
  if (!text || !model) return;
  const { reply, ms } = answer(text);
  const card = element('li', 'card');
  const said = element('p', 'said');
  said.append(element('span', 'source', heard ? 'Heard' : 'Typed'), `“${text}”`);
  const meta = element('p', 'meta', heard ? `Speech ${heard.ms.toFixed(0)} ms · ` : '');
  meta.append(`Command ${ms.toFixed(1)} ms`);
  if (heard) {
    const save = element('a', '', 'Save recording');
    save.href = URL.createObjectURL(heard.wav);
    save.download = `${text.replace(/\W+/g, '-')}.wav`;
    meta.append(' · ', save);
  }
  const raw = element('details', '');
  raw.append(element('summary', '', 'JSON'), element('code', '', reply || '(empty)'));
  card.append(said, actions(reply, heard), meta, raw);
  const log = $('log');
  log.prepend(card);
  if (log.children.length > 12) {
    const link = log.lastChild.querySelector('a');
    if (link) URL.revokeObjectURL(link.href);
    log.lastChild.remove();
  }
  card.scrollIntoView({ block: 'nearest' });
}

// The speech model runs as the repo's Python (speech.zip from `corrigan38 export`) in Pyodide.
async function loadEars(stage) {
  stage('Downloading the browser runtime (about 8 MB, first time only)…');
  await new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = `${PYODIDE}pyodide.js`;
    script.onload = resolve;
    script.onerror = () => reject(new Error('Python for the browser did not download'));
    document.head.append(script);
  });
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage('numpy');
  stage('Loading the speech model…');
  const bundle = await fetch('tv-remote-speech.zip?v=8d910d5828d7');
  if (!bundle.ok) throw new Error('tv-remote-speech.zip is missing');
  py.unpackArchive(await bundle.arrayBuffer(), 'zip');
  py.runPython(`
import numpy as np
from pathlib import Path
from corrigan38 import speech
listener = speech.load(Path("model.bin"), Path("lexicon.json"))
def hear(samples, rate):
    return speech.hear(listener, np.asarray(samples.to_py(), np.float32), int(rate))
`);
  return { hear: py.globals.get('hear'), seconds: py.runPython('speech.longest(listener)') };
}

function setMic(state, message) {
  const mic = $('mic');
  mic.disabled = state === 'busy';
  mic.classList.toggle('busy', state === 'busy');
  mic.classList.toggle('recording', state === 'recording');
  mic.setAttribute('aria-pressed', String(state === 'recording'));
  mic.setAttribute('aria-label', state === 'recording' ? 'Stop and hear' : 'Speak a command');
  $('state').dataset.mode = state;
  $('state').textContent = { ready: 'Ready', recording: 'Listening', busy: 'Working' }[state];
  $('speak').textContent = { ready: 'Speak', recording: 'Stop', busy: 'Working…' }[state];
  $('status').textContent = message;
}

// whole seconds a little under the model's limit, as the recorder starts and stops late
function seconds() {
  return Math.floor(ears.seconds - 0.2);
}

function lastLine(error) {
  return String(error.message || error).trim().split('\n').pop();
}

async function speak() {
  if (recorder) return stopRecording();
  setMic('busy', 'Starting…');
  try {
    if (!ears) {
      ears = await loadEars((message) => setMic('busy', message));
      $('hint').textContent = 'Audio stays on your device. No IR commands are sent.';
    }
    setMic('busy', 'Waiting for the microphone…');
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    try {
      record(stream);
    } catch (error) {
      stream.getTracks().forEach((track) => track.stop());
      recorder = null;
      throw error;
    }
  } catch (error) {
    const blocked = error.name === 'NotAllowedError';
    setMic('ready', blocked ? 'The microphone is blocked. Allow it for this page, then tap again.'
      : `Speech could not start: ${lastLine(error)}`);
  }
}

function stopRecording() {
  if (!recorder || recorder.state === 'inactive') return;
  setMic('busy', 'Processing audio…');
  recorder.stop();
}

function record(stream) {
  const chunks = [];
  const started = performance.now();
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (event) => chunks.push(event.data);
  let stopSignal;
  recorder.onstop = () => {
    stopSignal?.();
    stream.getTracks().forEach((track) => track.stop());
    clearTimeout(limit);
    clearInterval(clock);
    recorder = null;
    hear(new Blob(chunks));
  };
  recorder.start();
  try {
    stopSignal = showSignal(stream);
  } catch (error) {
    console.warn("Microphone visualization unavailable", error);
  }
  const limit = setTimeout(stopRecording, seconds() * 1000);
  const tick = () => {
    if (recorder.state !== 'recording') return;
    const left = Math.max(0, Math.ceil(seconds() - (performance.now() - started) / 1000));
    setMic('recording', `Listening… ${left} s left. Tap to stop.`);
  };
  const clock = setInterval(tick, 250);
  tick();
}

// 16-bit mono WAV, as `listen` reads from recordings/
function wavOf(samples, rate) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (at, value) => [...value].forEach((c, n) => view.setUint8(at + n, c.charCodeAt(0)));
  text(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  const clipped = (sample) => Math.max(-1, Math.min(1, sample)) * 32767;
  samples.forEach((sample, n) => view.setInt16(44 + n * 2, clipped(sample), true));
  return new Blob([view], { type: 'audio/wav' });
}

async function hear(blob) {
  setMic('busy', 'Working out what you said…');
  let message = READY;
  try {
    const context = new AudioContext();
    const audio = await context.decodeAudioData(await blob.arrayBuffer())
      .finally(() => context.close());
    const start = performance.now();
    const samples = audio.getChannelData(0);
    const text = ears.hear(samples, audio.sampleRate);
    const ms = performance.now() - start;
    if (text) send(text, { ms, wav: wavOf(samples, audio.sampleRate) });
    else message = 'It did not catch any words it knows. Try again, a little closer and slower.';
  } catch (error) {
    message = `Could not hear that: ${lastLine(error)}`;
  } finally {
    setMic('ready', message);
  }
}

const canRecord = Boolean(window.MediaRecorder && navigator.mediaDevices);
$('mic').hidden = !canRecord;
$('mic').addEventListener('click', speak);

for (const text of EXAMPLES) {
  const button = document.createElement('button');
  button.type = 'button';
  button.disabled = true;
  button.textContent = text;
  button.addEventListener('click', () => send(text));
  $('chips').append(button);
}

$('form').addEventListener('submit', (event) => {
  event.preventDefault();
  send($('text').value);
  $('text').value = '';
});

load().then(() => {
  $('text').disabled = $('send').disabled = false;
  document.querySelectorAll('#chips button').forEach((button) => button.disabled = false);
  setMic('ready', canRecord ? READY : 'Microphone unavailable. Type a command below.');
  if (!canRecord) $('state').textContent = 'Text only';
}).catch(() => {
  $('state').textContent = 'Unavailable';
  $('status').textContent = 'Could not load the command model. Reload the page to retry.';
});
