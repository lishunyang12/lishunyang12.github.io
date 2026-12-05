"use strict";
const sceneData = {
  bird: { prompt: "A hummingbird hovers beside purple flowers in bright sunlight.", seed: 45 },
  violin: { prompt: "A violinist plays on a city street in light rain.", seed: 44 }
};
const strategies = {
  native: "原版 Top‑6", fixed: "固定预算", independent: "独立自适应", joint: "跨 head 联合"
};
const $ = id => document.getElementById(id);
const fps = 12.5, last = 124, duration = 10;
let scene = "bird", layout = "pair", variant = "independent", frame = 0, audio = "";
let generation = 0, animation = 0, playing = false, attempt = 0, tracks = [];

function drawFrame(index, atEnd = false) {
  frame = Math.max(0, Math.min(last, index));
  $("timeline").value = frame;
  $("time").textContent = (atEnd ? duration : frame / fps).toFixed(2) + " / 10.00 s";
  $("timeline").setAttribute("aria-valuetext", "第 " + (frame + 1) + " 帧，共 125 帧");
}
function pause() {
  ++attempt;
  playing = false;
  cancelAnimationFrame(animation);
  for (const { el } of tracks) el.pause();
  $("play").textContent = "播放";
}
function seek(index) {
  pause();
  drawFrame(index);
  for (const {el} of tracks) {
    if (el.readyState >= 1) el.currentTime = frame / fps;
  }
}
function clock() {
  if (!playing) return;
  const lead = tracks[0].el;
  drawFrame(Math.floor(lead.currentTime * fps + 0.001));
  for (const {el} of tracks.slice(1)) {
    if (!el.seeking && el.readyState >= 2 && Math.abs(el.currentTime - lead.currentTime) > 1 / fps) {
      el.currentTime = lead.currentTime;
    }
  }
  animation = requestAnimationFrame(clock);
}
async function togglePlay() {
  if (playing) { pause(); return; }
  if ($("play").disabled || tracks.length === 0) return;
  if (frame === last) seek(0);
  const ticket = ++attempt;
  playing = true;
  $("play").textContent = "暂停";
  $("status").textContent = "";
  try {
    await Promise.all(tracks.map(({el}) => el.play()));
    if (ticket === attempt && playing) clock();
  } catch {
    if (ticket === attempt) { pause(); $("status").textContent = "播放中断，请重试或打开对应的原片。"; }
  }
}
function setAudio(name) {
  audio = name;
  for (const {key, el} of tracks) el.muted = key !== audio;
  $("audio").value = audio;
}
function makeOption(value, label) { return new Option(label, value); }
function render() {
  pause();
  const current = ++generation;
  tracks = [];
  $("cards").replaceChildren();
  $("play").disabled = true;
  $("status").textContent = "";
  const keys = layout === "pair" ? ["native", variant] : Object.keys(strategies);
  $("prompt").textContent = sceneData[scene].prompt;
  $("metadata").textContent = "Seed " + sceneData[scene].seed + "  ·  896 × 512  ·  12.5 fps  ·  10 s";
  document.querySelectorAll("[data-scene]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.scene === scene)));
  document.querySelectorAll("[data-layout]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.layout === layout)));
  $("audio").replaceChildren(makeOption("", "静音"), ...keys.map(k => makeOption(k, strategies[k])));
  if (!keys.includes(audio)) audio = "";
  for (const key of keys) {
    const card = $("card-template").content.firstElementChild.cloneNode(true);
    const name = card.querySelector(".cardname"), tools = card.querySelector(".cardtools");
    const el = card.querySelector("video");
    const path = "media/" + scene + "-" + key;
    name.textContent = layout === "pair" && key !== "native" ? "对照版本" : strategies[key];
    if (layout === "pair" && key !== "native") {
      const select = document.createElement("select");
      select.setAttribute("aria-label", "选择对照版本");
      select.append(...Object.keys(strategies).filter(k=>k!=="native").map(k=>makeOption(k, strategies[k])));
      select.value = variant;
      select.onchange = () => { variant = select.value; render(); };
      tools.append(select);
    }
    const link = document.createElement("a");
    link.href = path + ".mp4"; link.textContent = "原片"; link.target = "_blank"; link.rel = "noopener";
    link.setAttribute("aria-label", "单独打开" + strategies[key] + "原片");
    tools.append(link);
    el.setAttribute("aria-label", strategies[key] + "视频");
    el.muted = key !== audio;
    el.poster = path + ".jpg";
    tracks.push({key, el});
    el.onloadedmetadata = () => {
      if (generation !== current) return;
      el.currentTime = frame / fps;
      $("play").disabled = !tracks.every(t=>t.el.readyState>=1);
    };
    el.onended = () => {
      if (generation === current && playing) { pause(); drawFrame(last, true); }
    };
    el.onerror = () => {
      if (generation === current) { pause(); $("play").disabled = true; $("status").textContent = strategies[key] + "加载失败，可点击「原片」单独查看。"; }
    };
    el.src = path + ".mp4";
    $("cards").append(card);
  }
  setAudio(audio);
  drawFrame(frame);
  $("rows").replaceChildren(...Object.keys(strategies).map(key => {
    const r = window.RESULTS[scene + "-" + key];
    const tr = document.createElement("tr");
    const video = r.video, sound = r.audio;
    [strategies[key], video ? video.ssim.toFixed(3) : "参照", video ? video.psnr_db.toFixed(2)+" dB" : "—",
      sound ? sound.snr_db.toFixed(2)+" dB" : "—", r.sampler_s.toFixed(2)+" s"].forEach(s=>{
      const td = document.createElement("td"); td.textContent = s; tr.append(td);
    });
    return tr;
  }));
}
$("scenes").onclick = e => { const s=e.target.closest("[data-scene]")?.dataset.scene; if (s && s!==scene){scene=s;frame=0;render();} };
document.querySelector(".layout-options").onclick = e => { const l=e.target.closest("[data-layout]")?.dataset.layout; if(l && l!==layout){layout=l;render();} };
$("play").onclick = togglePlay;
$("back").onclick = ()=>seek(frame-1);
$("forward").onclick = ()=>seek(frame+1);
$("timeline").oninput = e=>seek(Number(e.target.value));
$("audio").onchange = e=>setAudio(e.target.value);
document.addEventListener("visibilitychange",()=>{if(document.hidden) pause();});
render();
