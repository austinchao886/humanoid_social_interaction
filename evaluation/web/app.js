const $ = id => document.getElementById(id);
const held = new Set();
const phases = {idle:"待命", starting:"載入模型與場景", initializing:"SONIC 初始化中", warmup:"G1 準備站姿",
  running:"操作中", stopping:"結束並儲存中", saving:"產生影片中", completed:"已儲存", cancelled:"已取消",
  failed:"執行失敗", interrupted:"已中斷"};
const labels = {"wave_beckon.mp4":"影片", "wrist_tracks.png":"手腕軌跡圖", "wrist_tracks.csv":"手腕 CSV",
  "handshake_sequence.mp4":"影片", "handshake_scores.json":"技能切換評分 JSON",
  "wrist_scores.json":"評分 JSON", "executed_trajectory.npz":"全身軌跡"};
let id = "", state = {}, current = "", view = "live", posting = false, sending = false, sent = "";
let checkpoints = [], lastFrame = "", lastFiles = "";

async function api(path, data) {
  const options = data ? {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)} : {};
  const response = await fetch(path, options);
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw Error(detail.error || "連線失敗 " + response.status);
  }
  return response.json();
}
function notice(message) {
  $("notice").textContent = message;
  $("notice").hidden = !message;
}
async function setup() {
  const data = await api("/api/setup");
  current = data.current || "";
  const chosen = $("checkpoint").value || data.default;
  $("checkpoint").replaceChildren();
  checkpoints = data.checkpoints;
  for (const item of checkpoints) {
    const option = new Option(item.path.split("/").slice(2).join("/") + (item.compatible ? "" : "（格式不相容）"), item.path);
    option.disabled = !item.compatible;
    $("checkpoint").add(option);
  }
  if (data.checkpoints.some(c => c.path === chosen && c.compatible)) $("checkpoint").value = chosen;
  const history = $("history");
  history.replaceChildren(new Option("目前試跑", ""));
  for (const run of data.history) {
    const time = new Date(run.started * 1000).toLocaleString("zh-TW", {month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"});
    history.add(new Option(time + " · " + run.checkpoint, run.id));
  }
  if (!id) id = current;
  history.value = id;
}
function drawMap(live) {
  const ctx = $("map").getContext("2d"), points = [live.robot, live.visitor];
  const x0 = (points[0][0] + points[1][0])/2, y0 = (points[0][1] + points[1][1])/2;
  const scale = Math.min(100, 390 / Math.max(2, Math.abs(points[0][0]-points[1][0])),
    710 / Math.max(2, Math.abs(points[0][1]-points[1][1])));
  ctx.fillStyle = "#f0f4ed"; ctx.fillRect(0,0,960,540);
  const screen = (x,y) => [480-(y-y0)*scale,270-(x-x0)*scale];
  ctx.strokeStyle = "#dbe3dc"; ctx.lineWidth = 1;
  for (let a = Math.floor(x0-270/scale); a <= x0+270/scale; a++) {
    const h = screen(a,0)[1]; ctx.beginPath(); ctx.moveTo(0,h); ctx.lineTo(960,h); ctx.stroke();
  }
  for (let b = Math.floor(y0-480/scale); b <= y0+480/scale; b++) {
    const w = screen(0,b)[0]; ctx.beginPath(); ctx.moveTo(w,0); ctx.lineTo(w,540); ctx.stroke();
  }
  points.forEach(([x,y,angle], i) => {
    const [cx,cy] = screen(x,y), rad = angle*Math.PI/180;
    ctx.fillStyle = ctx.strokeStyle = i ? "#a77925" : "#226f5b";
    ctx.beginPath(); ctx.arc(cx,cy,11,0,2*Math.PI); ctx.fill();
    ctx.lineWidth=4; ctx.beginPath(); ctx.moveTo(cx,cy); ctx.lineTo(cx-30*Math.sin(rad),cy-30*Math.cos(rad));ctx.stroke();
    ctx.font="17px sans-serif";ctx.fillText(i?"訪客":"G1",cx+14,cy+18);
  });
}
const controllable = () => id === current && state.phase === "running";
function render() {
  const phase = state.phase || "idle", live = state.live, active = ["starting","initializing","warmup","running","saving","stopping"].includes(phase);
  const enabled = controllable();
  $("phase").textContent = phases[phase] || phase;
  $("clock").textContent = (live?.time_s || 0).toFixed(2) + " s";
  $("dot").classList.toggle("live", enabled);
  $("start").disabled = posting || active || Boolean(current && current !== id) || !$("checkpoint").value;
  if (active && state.checkpoint) $("checkpoint").value = state.checkpoint;
  $("checkpoint").disabled = active;
  $("stop").disabled = posting || !active || id !== current || ["saving","stopping"].includes(phase);
  $("apply").disabled = !enabled;
  const selected = checkpoints.find(c => c.path === $("checkpoint").value);
  const skills = (active && state.skills) || selected?.skills || [];
  document.querySelectorAll("[data-key],[data-skill]").forEach(b => {
    if (b.dataset.skill) b.hidden = !skills.includes(b.dataset.skill);
    b.disabled = !enabled || b.hidden;
    b.classList.toggle("active", b.dataset.skill && b.dataset.skill === live?.skill);
    b.classList.toggle("pressed", held.has(b.dataset.key));
  });
  $("xy").textContent = live?.visitor ? live.visitor.slice(0,2).map(v=>v.toFixed(2)).join(", ")+" m" : "—";
  $("yaw").textContent = live?.visitor ? live.visitor[2].toFixed(1)+"°" : "—";
  $("activeSkill").textContent = live?.skill || "—";
  $("pendingSkill").textContent = live?.requested && live.requested !== live.skill ? "已要求 " + live.requested : "";
  const hasFrame = Boolean(state.frame && live?.visitor);
  $("frame").hidden = view !== "live" || !hasFrame;
  $("map").hidden = view !== "map" || !live?.visitor;
  $("emptyScene").hidden = view === "map" ? Boolean(live?.visitor) : hasFrame;
  $("emptyTitle").textContent = phase === "idle" ? "選擇 checkpoint 開始試跑" : phases[phase];
  if (view === "map" && live?.visitor) drawMap(live);
  if (hasFrame && view === "live") {
    const signature = id + ":" + live.time_s;
    if (signature !== lastFrame) {
      $("frame").src = "/api/frame?id="+id+"&t="+live.time_s;
      lastFrame = signature;
    }
  }
  const files = state.files || [];
  $("results").hidden = !files.length;
  const key = id + files.join();
  if (key !== lastFiles) {
    lastFiles = key;
    $("downloads").replaceChildren(...files.map(name => {
      const a=document.createElement("a"); a.textContent=labels[name]; a.href="/api/file?id="+id+"&name="+name;
      a.target="_blank"; a.rel="noopener"; return a;
    }));
  }
  if (state.detail) notice(state.detail);
}
async function poll() {
  try {
    const run=id, latest=await api("/api/state"+(run?"?id="+run:""));
    if (id === run) {
      current = latest.current || "";
      if (!id && current) { id=current; await setup(); }
      else { state=latest; render(); }
    }
  } catch (error) { notice(error.message); }
  setTimeout(poll,220);
}
async function action(callback) {
  if (posting) return;
  posting=true; notice(""); render();
  try { await callback(); } catch(error) { notice(error.message); }
  finally { posting=false; render(); }
}
$("checkpoint").onchange = render;
$("start").onclick = () => action(async () => {
  const result=await api("/api/start",{checkpoint:$("checkpoint").value});
  id=current=result.id; state={phase:"starting"}; lastFrame=""; await setup();
});
$("stop").onclick = () => action(async () => { await api("/api/stop",{id}); state.phase="stopping"; held.clear(); });
$("history").onchange=()=>{held.clear(); id=$("history").value||current; state={}; lastFrame="";notice("");render();};
$("pose").onsubmit=event=>{
  event.preventDefault();
  if (controllable()) action(()=>api("/api/pose",{id,pose:["x","y","yaw"].map(k=>Number(event.target.elements[k].value))}));
};
function skill(value) { if (controllable()) action(()=>api("/api/skill",{id,skill:value})); }
document.querySelectorAll("[data-skill]").forEach(b=>b.onclick=()=>skill(b.dataset.skill));
for(const name of ["live","map"]) $(name+"Tab").onclick=()=>{
  view=name; for(const tab of ["live","map"]) $(tab+"Tab").classList.toggle("selected",tab===name);render();
};
async function sendKeys() {
  if (!controllable() || sending) return;
  const keys=[...held].sort(), signature=keys.join("");
  if (!signature && !sent) return;
  sending=true;
  try { await api("/api/keys",{id,keys}); sent=signature; }
  catch(error) { held.clear(); notice(error.message); }
  finally { sending=false; }
}
function release() { held.clear(); sendKeys(); }
document.querySelectorAll("[data-key]").forEach(button=>{
  button.onpointerdown=e=>{e.preventDefault();button.setPointerCapture(e.pointerId);held.add(button.dataset.key);sendKeys();};
  button.onpointerup=button.onpointercancel=button.onlostpointercapture=()=>{held.delete(button.dataset.key);sendKeys();};
});
window.addEventListener("keydown", e=>{
  if (!controllable() || e.target.closest("input,select,textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
  const k=e.key.toLowerCase();
  if ("wasdqe".split("").includes(k)) {e.preventDefault();held.add(k);sendKeys();}
  if (!e.repeat) {
    const button = [...document.querySelectorAll("[data-skill]:enabled")].find(b => b.querySelector("kbd").textContent === k);
    if (button) {e.preventDefault();button.click();}
  }
});
window.addEventListener("keyup",e=>{held.delete(e.key.toLowerCase());sendKeys();});
window.addEventListener("blur",release);
document.addEventListener("visibilitychange",()=>{if(document.hidden) release();});
setInterval(sendKeys,100);
setup().then(poll).catch(error=>notice(error.message));
