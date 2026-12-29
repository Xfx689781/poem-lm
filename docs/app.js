import * as ort from "./ort/ort.wasm.min.mjs";
import { makeRunner, makeStoi, unknownChars, writePoem } from "./poem.js";

const WASM_URL = "./ort/ort-wasm-simd-threaded.wasm";
const WASM_BYTES = 14848852; // onnxruntime-web 1.31.1 的 wasm 大小，只用来算进度
const LINES = { 五绝: 4, 七绝: 4, 五律: 8, 七律: 8 };
const $ = (id) => document.getElementById(id);

let model = null, busy = false, last = null, kind = "七绝";

// ---------- 加载 ----------
function setProgress(frac, text) {
  const pct = Math.round(Math.min(frac, 1) * 100);
  $("bar").style.width = `${pct}%`;
  $("bar-wrap").setAttribute("aria-valuenow", String(pct));
  $("progress-text").textContent = text;
}

// 读屏播报只在关键时刻更新一次，避免逐字、逐块刷屏
const announce = (text) => { $("announce").textContent = text; };

async function fetchBytes(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} 下载失败（${res.status}）`);
  if (!res.body) { const b = new Uint8Array(await res.arrayBuffer()); onBytes(b.length); return b; }
  const reader = res.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); n += value.length; onBytes(n);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function load() {
  if (location.protocol === "file:") throw new Error("直接双击打开 index.html 加载不了模型，请用本地服务器打开（例如 python -m http.server）。");
  const getJson = async (url) => {
    const r = await fetch(url, { cache: "no-cache" });
    if (!r.ok) throw new Error(`${url} 下载失败（${r.status}）`);
    return r.json();
  };
  const [meta, vocab] = await Promise.all([getJson("meta.json"), getJson("vocab.json")]);
  if (vocab.length !== meta.vocab) throw new Error("词表和模型版本对不上，请强制刷新页面（Ctrl+F5）后重试。");
  const total = meta.model_bytes + WASM_BYTES, got = { model: 0, wasm: 0 };
  const show = () => {
    const n = got.model + got.wasm;
    setProgress(n / total * 0.97, `正在下载模型 ${(n / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`);
  };
  const [bytes, wasm] = await Promise.all([
    fetchBytes("model.onnx", (n) => { got.model = n; show(); }),
    fetchBytes(WASM_URL, (n) => { got.wasm = n; show(); }),
  ]);
  setProgress(0.98, "正在启动模型…");
  ort.env.wasm.numThreads = 1;                // 单线程，GitHub Pages 上不需要特殊响应头
  ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href; // 必须是绝对地址，相对路径会被解析到 ort/ort/
  ort.env.wasm.wasmBinary = wasm.buffer;
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  return { meta, vocab, stoi: makeStoi(vocab), run: makeRunner(ort, session, meta) };
}

// ---------- 表单 ----------
// “|【】”是模型输入格式里的分隔符，出现在标题里会打乱格式，去掉（checkTitle 会提示）
const SEP = /[|【】]/g;
const titleOf = () => $("title").value.replace(SEP, "").trim() || $("title").placeholder;

function checkTitle() {
  const msgs = [];
  if (SEP.test($("title").value)) msgs.push("标题里的“|【】”会被去掉。");
  SEP.lastIndex = 0;
  if (model) {
    const bad = unknownChars(titleOf(), model.stoi);
    if (bad.length) msgs.push(`标题里的“${bad.join("、")}”模型没学过，会被当成不认识的字，写出来可能不太切题。`);
  }
  $("title-warn").textContent = msgs.join("");
}

function checkHead() {
  const head = [...$("head").value.trim()], max = LINES[kind];
  let msg = "";
  if (head.length > max) msg = `${kind}只有 ${max} 句，藏头最多 ${max} 个字。`;
  else if (model) {
    const bad = unknownChars(head.join(""), model.stoi).concat(head.filter((c) => /[，。|【】]/.test(c)));
    if (bad.length) msg = `藏头里的“${[...new Set(bad)].join("、")}”不能用，换一个字试试。`;
  }
  $("head-warn").textContent = msg;
  return !msg;
}

function setKind(k) {
  kind = k;
  document.querySelectorAll(".kinds button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.kind === k)));
  $("head").maxLength = LINES[k];
  $("head-hint").textContent = `每句第一个字依次用这几个字，${LINES[k] === 4 ? "绝句" : "律诗"}最多 ${LINES[k]} 个字`;
  checkHead();
}

function showPoem(title, text, done) {
  const box = $("poem");
  box.replaceChildren();
  const h = document.createElement("h2"); h.textContent = `《${title}》`;
  const p = document.createElement("div"); p.className = "lines";
  p.textContent = text.replace(/。/g, "。\n").trimEnd() + (done ? "" : "▍");
  box.append(h, p);
}

function showMessage(text, cls = "empty") {
  const p = document.createElement("p"); p.className = cls; p.textContent = text;
  $("poem").replaceChildren(p);
}

async function generate(e) {
  e.preventDefault();
  if (!model || busy || !checkHead()) return;
  const title = titleOf(), head = $("head").value.trim();
  const temp = Math.min(Math.max(Number($("temp").value) || 0.8, 0.1), 2);
  const repRaw = $("rep").value.trim();
  const rep = repRaw === "" ? 1 : Math.min(Math.max(Number(repRaw) || 0, 0), 3); // 清空时用默认 1.0
  busy = true; $("go").disabled = true; $("copy").disabled = true; $("go").textContent = "正在写…";
  last = null;
  $("poem").setAttribute("aria-busy", "true");
  announce("正在写诗…");
  showPoem(title, "", false);
  try {
    const text = await writePoem({ ...model, title, kind, temp, head, rep, onChar: (t) => showPoem(title, t, false) });
    if (!text.replace(/[，。]/g, "")) {
      showMessage("模型这次没写出来，再试一次吧。");
      announce("模型这次没写出来，再试一次吧。");
    } else {
      showPoem(title, text, true);
      last = { title, text };
      $("copy").disabled = false;
      announce(`《${title}》${text}`);
    }
  } catch (err) {
    showMessage(String(err.message || err), "err");
    announce(String(err.message || err));
  } finally {
    $("poem").setAttribute("aria-busy", "false");
    busy = false; $("go").disabled = false; $("go").textContent = "再写一首";
  }
}

async function copyPoem() {
  if (!last) return;
  const text = `《${last.title}》\n${last.text.replace(/。/g, "。\n").trimEnd()}\n——由小模型生成`;
  let ok = true;
  try { await navigator.clipboard.writeText(text); }
  catch {
    const t = document.createElement("textarea");
    t.value = text; t.readOnly = true;
    t.style.cssText = "position:fixed;top:0;left:0;opacity:0;font-size:16px"; // 不引起滚动和 iOS 放大
    document.body.append(t); t.select();
    try { ok = document.execCommand("copy"); } catch { ok = false; }
    t.remove();
  }
  $("copy").textContent = ok ? "已复制" : "复制失败";
  announce(ok ? "已复制" : "复制失败，请长按诗句手动复制");
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => { $("copy").textContent = "复制"; }, 1500);
}
let copyTimer = 0;

document.querySelectorAll(".kinds button").forEach((b) => b.addEventListener("click", () => setKind(b.dataset.kind)));
$("temp").addEventListener("input", () => { $("temp-val").textContent = Number($("temp").value).toFixed(1); });
$("title").addEventListener("input", checkTitle);
$("head").addEventListener("input", checkHead);
$("form").addEventListener("submit", generate);
$("copy").addEventListener("click", copyPoem);

load().then((m) => {
  model = m;
  setProgress(1, "模型已就绪");
  setTimeout(() => { $("progress").hidden = true; }, 800);
  $("go").disabled = false;
  showMessage("模型已就绪。填好标题，点“写一首”。");
  announce("模型已就绪");
  checkTitle(); checkHead();
}).catch((err) => {
  setProgress(0, `加载失败：${err.message || err}`);
  announce(`模型加载失败：${err.message || err}`);
  showMessage("模型没有加载成功，请刷新页面重试。", "err");
});
