const $ = (s) => document.querySelector(s);

// ---------- random numbers (seeded so a reset gives the same data) ----------
let seed = 1;
const rand = () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const randn = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());

// ---------- datasets, all inside [-1, 1] ----------
const DATA = {
  circle(n, noise) {
    return Array.from({ length: n }, (_, i) => {
      const label = i % 2;
      const r = label ? 0.45 * Math.sqrt(rand()) : 0.7 + 0.3 * rand();
      const a = rand() * 2 * Math.PI;
      return { x: r * Math.cos(a) + randn() * noise * 0.4, y: r * Math.sin(a) + randn() * noise * 0.4, label };
    });
  },
  xor(n, noise) {
    return Array.from({ length: n }, () => {
      const x = (rand() * 2 - 1) * 0.92, y = (rand() * 2 - 1) * 0.92;
      return { x: x + randn() * noise * 0.3, y: y + randn() * noise * 0.3, label: x * y > 0 ? 1 : 0 };
    });
  },
  moons(n, noise) {
    return Array.from({ length: n }, (_, i) => {
      const label = i % 2, a = rand() * Math.PI;
      const x = label ? 0.5 - 0.75 * Math.cos(a) : 0.75 * Math.cos(a) - 0.5;
      const y = label ? 0.25 - 0.75 * Math.sin(a) : 0.75 * Math.sin(a) - 0.25;
      return { x: x * 0.72 + randn() * noise * 0.4, y: y * 1.3 + randn() * noise * 0.4, label };
    });
  },
  spiral(n, noise) {
    return Array.from({ length: n }, (_, i) => {
      const label = i % 2, t = 0.08 + 0.92 * rand();
      const a = t * 3.2 * Math.PI + (label ? Math.PI : 0);
      return { x: 0.95 * t * Math.cos(a) + randn() * noise * 0.25, y: 0.95 * t * Math.sin(a) + randn() * noise * 0.25, label };
    });
  },
};

// ---------- input features ----------
const FEATURES = [
  { id: "x", name: "x", f: (x) => x, on: true },
  { id: "y", name: "y", f: (x, y) => y, on: true },
  { id: "xx", name: "x²", f: (x) => x * x },
  { id: "yy", name: "y²", f: (x, y) => y * y },
  { id: "xy", name: "x·y", f: (x, y) => x * y },
  { id: "sx", name: "sin x", f: (x) => Math.sin(Math.PI * x) },
  { id: "sy", name: "sin y", f: (x, y) => Math.sin(Math.PI * y) },
];
const active = () => FEATURES.filter((f) => f.on);
const embed = (x, y) => active().map((f) => f.f(x, y));

// ---------- the network: tanh hidden layers, sigmoid output, cross-entropy ----------
class Net {
  constructor(sizes) {
    this.sizes = sizes;
    this.W = []; this.b = [];
    for (let l = 1; l < sizes.length; l++) {
      const s = Math.sqrt(2 / (sizes[l - 1] + sizes[l]));
      this.W.push(Array.from({ length: sizes[l] }, () => Array.from({ length: sizes[l - 1] }, () => randn() * s * 1.6)));
      this.b.push(new Array(sizes[l]).fill(0));
    }
  }
  forward(input) {
    const acts = [input];
    let a = input;
    for (let l = 0; l < this.W.length; l++) {
      const last = l === this.W.length - 1;
      a = this.W[l].map((row, j) => {
        let z = this.b[l][j];
        for (let k = 0; k < row.length; k++) z += row[k] * a[k];
        return last ? 1 / (1 + Math.exp(-z)) : Math.tanh(z);
      });
      acts.push(a);
    }
    return acts;
  }
  predict(input) { const a = this.forward(input); return a[a.length - 1][0]; }
  trainBatch(batch, lr) {
    const gW = this.W.map((m) => m.map((r) => r.map(() => 0)));
    const gb = this.b.map((v) => v.map(() => 0));
    for (const { input, label } of batch) {
      const acts = this.forward(input);
      let delta = [acts[acts.length - 1][0] - label];
      for (let l = this.W.length - 1; l >= 0; l--) {
        const prev = acts[l];
        for (let j = 0; j < delta.length; j++) {
          gb[l][j] += delta[j];
          for (let k = 0; k < prev.length; k++) gW[l][j][k] += delta[j] * prev[k];
        }
        if (l > 0) {
          const next = new Array(prev.length).fill(0);
          for (let k = 0; k < prev.length; k++) {
            let s = 0;
            for (let j = 0; j < delta.length; j++) s += this.W[l][j][k] * delta[j];
            next[k] = s * (1 - prev[k] * prev[k]);
          }
          delta = next;
        }
      }
    }
    const n = batch.length;
    for (let l = 0; l < this.W.length; l++) {
      for (let j = 0; j < this.W[l].length; j++) {
        this.b[l][j] -= (lr * gb[l][j]) / n;
        for (let k = 0; k < this.W[l][j].length; k++) this.W[l][j][k] -= (lr * gW[l][j][k]) / n;
      }
    }
  }
}

// ---------- state ----------
let net, train, test, epoch, history, logged, playing = false;

function build() {
  const hidden = +$("#layers").value, units = +$("#units").value;
  net = new Net([active().length, ...Array(hidden).fill(units), 1]);
}

function makeData() {
  seed = 7;
  const noise = +$("#noise").value, kind = $("#dataset").value;
  const all = DATA[kind](300, noise).map((p) => ({ ...p, input: null }));
  train = all.slice(0, 200); test = all.slice(200);
}

function embedAll() { [...train, ...test].forEach((p) => (p.input = embed(p.x, p.y))); }

function reset() {
  seed = 99;
  epoch = 0; history = []; logged = -1;
  build(); embedAll(); stats(); draw();
}

function loss(set) {
  let l = 0, ok = 0;
  for (const p of set) {
    const q = net.predict(p.input);
    l -= p.label ? Math.log(q + 1e-9) : Math.log(1 - q + 1e-9);
    ok += (q > 0.5) === !!p.label;
  }
  return { loss: l / set.length, acc: ok / set.length };
}

function runEpoch() {
  const order = train.map((_, i) => i).sort(() => rand() - 0.5);
  const lr = +$("#lr").value;
  for (let i = 0; i < order.length; i += 10) net.trainBatch(order.slice(i, i + 10).map((j) => train[j]), lr);
  epoch++;
}

function stats() {
  const t = loss(train), v = loss(test);
  // log every 4th epoch once, even if stats() is called twice for it
  if (epoch !== logged && (epoch % 4 === 0 || !history.length)) { history.push([t.loss, v.loss]); logged = epoch; }
  $("#epoch").textContent = epoch;
  $("#tloss").textContent = t.loss.toFixed(3);
  $("#vloss").textContent = v.loss.toFixed(3);
  $("#vacc").textContent = (v.acc * 100).toFixed(0) + "%";
}

// ---------- drawing ----------
const map = $("#map").getContext("2d");
const off = document.createElement("canvas"); off.width = off.height = 64;
const offCtx = off.getContext("2d");
const BLUE = [47, 109, 181], ORANGE = [232, 131, 58];

function draw() {
  const img = offCtx.createImageData(64, 64);
  for (let j = 0; j < 64; j++) for (let i = 0; i < 64; i++) {
    const x = (i / 63) * 2 - 1, y = 1 - (j / 63) * 2;
    const p = net.predict(embed(x, y));
    const c = p > 0.5 ? BLUE : ORANGE, k = Math.min(1, Math.abs(p - 0.5) * 2);
    const o = (j * 64 + i) * 4;
    for (let m = 0; m < 3; m++) img.data[o + m] = 255 + (c[m] - 255) * (0.18 + 0.62 * k);
    img.data[o + 3] = 255;
  }
  offCtx.putImageData(img, 0, 0);
  const W = $("#map").width;
  map.imageSmoothingEnabled = true;
  map.drawImage(off, 0, 0, W, W);
  const px = (x) => ((x + 1) / 2) * W, py = (y) => ((1 - y) / 2) * W;
  for (const set of [train, test]) for (const p of set) {
    map.beginPath();
    map.arc(px(p.x), py(p.y), set === train ? 4.2 : 3.4, 0, 2 * Math.PI);
    map.fillStyle = p.label ? "rgb(47,109,181)" : "rgb(232,131,58)";
    map.fill();
    map.lineWidth = set === train ? 1.5 : 2;
    map.strokeStyle = set === train ? "#fff" : "#1d2b3a";
    map.stroke();
  }
  drawLoss();
}

function drawLoss() {
  const c = $("#loss"), g = c.getContext("2d"), W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  if (history.length < 2) return;
  const max = Math.max(0.8, ...history.flat());
  [[0, "#2f6db5"], [1, "#e8833a"]].forEach(([idx, col]) => {
    g.beginPath();
    history.forEach((h, i) => {
      const x = 8 + (i / Math.max(1, history.length - 1)) * (W - 16), y = H - 8 - (h[idx] / max) * (H - 16);
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    });
    g.strokeStyle = col; g.lineWidth = 2; g.stroke();
  });
  g.fillStyle = "#6d7480"; g.font = "11px sans-serif";
  g.fillText("loss: train (blue), test (orange)", 10, 14);
}

function frame() {
  if (playing) {
    for (let i = 0; i < 3; i++) { runEpoch(); stats(); }
    draw();
  }
  requestAnimationFrame(frame);
}

// ---------- wiring ----------
$("#features").innerHTML = FEATURES.map((f) => `<label><input type="checkbox" data-id="${f.id}" ${f.on ? "checked" : ""}> ${f.name}</label>`).join("");
$("#features").addEventListener("change", (e) => {
  const f = FEATURES.find((x) => x.id === e.target.dataset.id);
  f.on = e.target.checked;
  if (!active().length) { f.on = true; e.target.checked = true; }
  reset();
});
$("#dataset").addEventListener("change", () => { makeData(); reset(); });
$("#noise").addEventListener("input", (e) => { $("#noise-o").textContent = (+e.target.value).toFixed(2); makeData(); reset(); });
$("#layers").addEventListener("change", reset);
$("#units").addEventListener("input", (e) => { $("#units-o").textContent = e.target.value; reset(); });
$("#reset").addEventListener("click", reset);
$("#step").addEventListener("click", () => { runEpoch(); stats(); draw(); });
$("#play").addEventListener("click", (e) => {
  playing = !playing;
  e.target.textContent = playing ? "Pause" : "Play";
});

makeData();
reset();
frame();
