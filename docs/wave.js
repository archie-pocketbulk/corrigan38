const wave = document.getElementById('wave');
const brush = wave.getContext('2d');
let frame;

function drawWave(samples) {
  const width = wave.clientWidth;
  const height = wave.clientHeight;
  const scale = window.devicePixelRatio || 1;
  wave.width = width * scale;
  wave.height = height * scale;
  brush.scale(scale, scale);
  const count = Math.floor(width / 6);
  brush.lineCap = 'round';
  brush.lineWidth = 3;
  for (let index = 0; index < count; index++) {
    const position = index / (count - 1);
    const x = 3 + position * (width - 6);
    const envelope = Math.sin(Math.PI * position) ** 2;
    const pulse = Math.abs(Math.sin(position * 19) * Math.cos(position * 37));
    const texture = Math.abs(Math.sin(index * 43.7));
    const idle = (.12 + .88 * pulse) * (.55 + .45 * texture);
    const level = samples ? Math.min(1, Math.abs(samples[Math.floor(position * 511)]) * 6) : idle;
    const size = Math.max(.1, level * envelope * height * .49);
    brush.strokeStyle = samples ? '#ff7844' : 'rgba(255,126,75,' + (.35 + envelope * .65) + ')';
    brush.beginPath();
    brush.moveTo(x, height / 2 - size);
    brush.lineTo(x, height / 2 + size);
    brush.stroke();
  }
}

function showSignal(stream) {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return () => {};
  const context = new AudioContext();
  const source = context.createMediaStreamSource(stream);
  const analyser = context.createAnalyser();
  analyser.fftSize = 512;
  source.connect(analyser);
  const samples = new Float32Array(analyser.fftSize);
  function update() {
    analyser.getFloatTimeDomainData(samples);
    drawWave(samples);
    frame = requestAnimationFrame(update);
  }
  update();
  return () => {
    cancelAnimationFrame(frame);
    source.disconnect();
    context.close();
    drawWave();
  };
}

new ResizeObserver(() => drawWave()).observe(wave);
