"""Blind human-labelled gold-set scaffolder & G05/G18 calibration benchmark harness."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_GOLD_THRESHOLDS: dict[str, float] = {
    "hand_recall": 0.85, "wrist_pck": 0.85, "chirality_acc": 0.95, "hand_precision": 0.90,
    "contact_precision": 0.80, "contact_recall": 0.80, "boundary_f1": 0.70, "caption_correct": 0.80,
    "match_dist": 0.10, "pck_dist": 0.03, "boundary_tol_s": 0.50,
}

def build_pipeline_eval_view(episode_dir: Path) -> dict[str, Any]:
    ep_dir = Path(episode_dir)
    ev_p = ep_dir / "pipeline_eval_view.json"
    if ev_p.exists():
        try:
            import hashlib
            existing = json.loads(ev_p.read_text(encoding="utf-8"))
            prov = existing.get("provenance") or {}
            rep_p = ep_dir / "run_report.json"
            ann_p_chk = ep_dir / "annotations.json"
            fresh_mtime = (not rep_p.exists()) or (ev_p.stat().st_mtime + 1.0 >= rep_p.stat().st_mtime)
            ann_ok = True
            if ann_p_chk.exists() and prov.get("annotations_sha256"):
                ann_ok = hashlib.sha256(ann_p_chk.read_bytes()).hexdigest() == str(prov["annotations_sha256"])
            if prov and existing.get("frames") and fresh_mtime and ann_ok:
                if "image_size_wh" not in existing and existing.get("image_size"):
                    existing["image_size_wh"] = existing["image_size"]
                if "image_size" not in existing and existing.get("image_size_wh"):
                    existing["image_size"] = existing["image_size_wh"]
                return existing
        except Exception:  # noqa: BLE001, S110
            pass
    rep = json.loads((ep_dir / "run_report.json").read_text(encoding="utf-8"))
    vid = rep.get("video") or {}
    w, h = max(int(vid.get("width", 640)), 1), max(int(vid.get("height", 360)), 1)
    frames_out: list[dict[str, Any]] = []
    segs_out: list[dict[str, Any]] = []
    ir_p, ann_p = ep_dir / "parquet_json" / "episode_ir.json", ep_dir / "annotations.json"
    if ir_p.exists():
        ir = json.loads(ir_p.read_text(encoding="utf-8"))
        for fr in ir.get("frames", []):
            hs = []
            for side, key, tkey in (("left", "left_hand", "tactile_left"), ("right", "right_hand", "tactile_right")):
                hd, tac = fr.get(key) or {}, fr.get(tkey) or {}
                lms = hd.get("landmarks_2d_px") or []
                ok = bool(hd.get("detected")) and len(lms) >= 1
                hs.append({"side": side, "valid": ok, "wrist_xy_norm": [round(float(lms[0][0]) / w, 5) if ok else 0.0, round(float(lms[0][1]) / h, 5) if ok else 0.0], "contact": bool(float(tac.get("contact_prob", 0.0)) >= 0.5)})
            frames_out.append({"frame_idx": int(fr["frame_idx"]), "hands": hs})
        for idx, s in enumerate(ir.get("segments", [])):
            segs_out.append({"index": idx, "start_s": float(s.get("start_s", 0.0)), "end_s": float(s.get("end_s", 0.0)), "caption": str(s.get("semantic_description", ""))})
    elif ann_p.exists():
        ann = json.loads(ann_p.read_text(encoding="utf-8"))
        for fr in ann.get("frames", []):
            hs = []
            for side, key in (("left", "left_hand"), ("right", "right_hand")):
                hd = fr.get(key) or {}; lms = hd.get("landmarks") or []; ok = bool(lms)
                hs.append({"side": side, "valid": ok, "wrist_xy_norm": [round(float(lms[0]["x"]), 5) if ok else 0.0, round(float(lms[0]["y"]), 5) if ok else 0.0], "contact": bool(hd.get("contact", False))})
            frames_out.append({"frame_idx": int(fr["frame_idx"]), "hands": hs})
        for idx, s in enumerate(ann.get("segments", [])):
            segs_out.append({"index": idx, "start_s": float(s.get("start_s", 0.0)), "end_s": float(s.get("end_s", 0.0)), "caption": str(s.get("caption", s.get("semantic_description", "")))})
    view = {"schema_version": "ego_eval_view_v1", "schema": "ego_eval_view_v1", "episode_id": str(rep.get("episode_id", ep_dir.name)), "image_size": [w, h], "image_size_wh": [w, h], "frames": frames_out, "segments": segs_out}
    (ep_dir / "pipeline_eval_view.json").write_text(json.dumps(view, indent=2), encoding="utf-8")
    return view

def scaffold_blind_gold_templates(episode_dirs: list[Path], output_gold_json: Path, output_chirality_csv: Path, *, samples_per_episode: int = 20) -> dict[str, Any]:
    eps_block, csv_rows = {}, []
    for ep_dir in sorted(episode_dirs):
        if not (ep_dir / "run_report.json").exists(): continue
        view = build_pipeline_eval_view(ep_dir)
        ep_id, frames = view["episode_id"], view["frames"]
        if not frames: continue
        s_idxs = np.linspace(0, len(frames) - 1, min(len(frames), max(1, samples_per_episode)), dtype=int)
        hf, cf = [], []
        for s_i in s_idxs:
            fi = int(frames[int(s_i)]["frame_idx"])
            hf.append({"frame_idx": fi, "hands": []}); cf.append({"frame_idx": fi, "hand": "right", "contact": None})
            csv_rows.append({"clip_id": ep_id, "frame_idx": fi, "wrist_x_norm": "", "true_side_of_wearer_hand_in_image": ""})
        eps_block[ep_id] = {"image_size": view["image_size_wh"], "image_size_wh": view["image_size_wh"], "hand_frames": hf, "contact_frames": cf, "segment_boundaries_s": [],
                            "caption_ratings": [{"segment_index": s["index"], "caption": s["caption"], "correct": None} for s in view["segments"][:10]], "head_frames": []}
    output_gold_json.parent.mkdir(parents=True, exist_ok=True)
    output_gold_json.write_text(json.dumps({"schema_version": "ego_gold_v1", "schema": "ego_gold_v1", "blind": True, "label_status": "unlabelled_blind_template", "created_utc": datetime.now(timezone.utc).isoformat(), "episodes": eps_block}, indent=2), encoding="utf-8")
    output_chirality_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_chirality_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "frame_idx", "wrist_x_norm", "true_side_of_wearer_hand_in_image"])
        w.writeheader(); w.writerows(csv_rows)
        html_p = write_blind_annotator_html(output_gold_json, output_gold_json.parent / "blind_annotator.html", episode_dirs=episode_dirs)
    return {"annotator_html": str(html_p), "gold_json": str(output_gold_json), "chirality_csv": str(output_chirality_csv), "episodes_scaffolded": len(eps_block), "frames_sampled": len(csv_rows)}

def evaluate_episode_against_gold(episode_dir: Path, gold_json_path: Path, *, thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    ep_dir, view = Path(episode_dir), build_pipeline_eval_view(episode_dir)
    gold = json.loads(Path(gold_json_path).read_text(encoding="utf-8"))
    t_cfg = {**DEFAULT_GOLD_THRESHOLDS, **(thresholds or {})}
    ep_id = view["episode_id"]; g_ep = (gold.get("episodes") or {}).get(ep_id)
    if g_ep is None: return {"episode_id": ep_id, "calibrated": False, "reason": "episode_not_in_gold_set"}
    size = tuple(g_ep.get("image_size_wh") or view["image_size_wh"])
    _dist = lambda a, b: float(np.hypot((a[0] - b[0]) * size[0], (a[1] - b[1]) * size[1]) / max(size))
    by_fr = {int(f["frame_idx"]): [h for h in f.get("hands", []) if h.get("valid")] for f in view["frames"]}
    gw = matched = pck = chir_ok = chir_n = pipe_tot = pipe_good = 0
    for fr in g_ep.get("hand_frames", []):
        ghs, phs = fr.get("hands", []), list(by_fr.get(int(fr["frame_idx"]), []))
        pipe_tot += len(phs); used, gmatch = set(), {}
        for d, gi, pi in sorted((_dist(g["wrist_xy_norm"], p["wrist_xy_norm"]), gi, pi) for gi, g in enumerate(ghs) for pi, p in enumerate(phs)):
            if d <= t_cfg["match_dist"] and gi not in gmatch and pi not in used: gmatch[gi] = (pi, d); used.add(pi)
        for gi, g in enumerate(ghs):
            if g.get("wearer"): gw += 1
            if gi in gmatch and g.get("wearer"):
                pi, d = gmatch[gi]; matched += 1; pck += int(d <= t_cfg["pck_dist"]); chir_n += 1; chir_ok += int(phs[pi].get("side") == g.get("side"))
        pipe_good += sum(1 for gi in gmatch if ghs[gi].get("wearer"))
    c_idx = {(int(f["frame_idx"]), h.get("side")): bool(h.get("contact")) for f in view["frames"] for h in f.get("hands", [])}
    tp = fp = fn = 0
    for c in g_ep.get("contact_frames", []):
        if c.get("contact") is None: continue
        pred, gt = c_idx.get((int(c["frame_idx"]), c["hand"]), False), bool(c["contact"])
        tp += int(gt and pred); fp += int((not gt) and pred); fn += int(gt and not pred)
    cp = (tp / (tp + fp)) if (tp + fp) else None; cr = (tp / (tp + fn)) if (tp + fn) else None
    cf1 = (2 * cp * cr / (cp + cr)) if (cp is not None and cr is not None and (cp + cr) > 0) else None
    gb = sorted(float(x) for x in g_ep.get("segment_boundaries_s", [])); pb = sorted(float(s["start_s"]) for s in view.get("segments", []))[1:]
    bf1 = None
    if gb:
        ub, btp = set(), 0
        for x in gb:
            best = min(((abs(x - y), j) for j, y in enumerate(pb) if j not in ub), default=None)
            if best and best[0] <= t_cfg["boundary_tol_s"]: btp += 1; ub.add(best[1])
        bp, br = (btp / len(pb) if pb else 0.0), btp / len(gb); bf1 = (2 * bp * br / (bp + br)) if (bp + br) > 0 else 0.0
    smap = {int(s["index"]): s for s in view.get("segments", [])}
    cap_ok = cap_n = 0
    for r in g_ep.get("caption_ratings", []):
        if r.get("correct") is None: continue
        s = smap.get(int(r["segment_index"]))
        if s and str(s.get("caption", "")).strip() == str(r.get("caption", "")).strip(): cap_n += 1; cap_ok += int(bool(r["correct"]))
    metrics = {"wearer_hand_recall": round(matched / gw, 4) if gw else None, "wrist_pck": round(pck / gw, 4) if gw else None,
               "chirality_accuracy": round(chir_ok / chir_n, 4) if chir_n else None, "hand_precision": round(pipe_good / pipe_tot, 4) if pipe_tot else None,
               "contact_precision": round(cp, 4) if cp is not None else None, "contact_recall": round(cr, 4) if cr is not None else None,
               "contact_f1": round(cf1, 4) if cf1 is not None else None, "boundary_f1": round(bf1, 4) if bf1 is not None else None,
               "caption_accuracy": round(cap_ok / cap_n, 4) if cap_n else None}
    checks = {"blind_gold_declared": bool(gold.get("blind") is True and gold.get("schema") == "ego_gold_v1"),
              "hand_recall_ok": metrics["wearer_hand_recall"] is None or metrics["wearer_hand_recall"] >= t_cfg["hand_recall"],
              "wrist_pck_ok": metrics["wrist_pck"] is None or metrics["wrist_pck"] >= t_cfg["wrist_pck"],
              "chirality_ok": metrics["chirality_accuracy"] is None or metrics["chirality_accuracy"] >= t_cfg["chirality_acc"],
              "hand_precision_ok": metrics["hand_precision"] is None or metrics["hand_precision"] >= t_cfg["hand_precision"],
              "contact_ok": (metrics["contact_precision"] is None or metrics["contact_precision"] >= t_cfg["contact_precision"]) and (metrics["contact_recall"] is None or metrics["contact_recall"] >= t_cfg["contact_recall"]),
              "boundary_ok": metrics["boundary_f1"] is None or metrics["boundary_f1"] >= t_cfg["boundary_f1"],
              "caption_ok": metrics["caption_accuracy"] is None or metrics["caption_accuracy"] >= t_cfg["caption_correct"]}
    rep_out = {"episode_id": ep_id, "calibrated": bool(all(checks.values()) and (gw > 0 or cap_n > 0 or len(gb) > 0)), "metrics": metrics, "checks": checks, "thresholds": t_cfg}
    (ep_dir / "gold_benchmark_report.json").write_text(json.dumps(rep_out, indent=2), encoding="utf-8")
    return rep_out




def _extract_sampled_frames_b64(episode_dirs: list[Path] | None, gold_raw: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Extract base64-encoded JPEG thumbnails for sampled blind-gold frames so annotators click directly on real pixels."""
    import base64

    import cv2

    out: dict[str, dict[str, str]] = {}
    if not episode_dirs:
        return out
    ep_map: dict[str, Path] = {}
    for d in episode_dirs:
        rp = Path(d) / "run_report.json"
        if rp.exists():
            try:
                ep_map[str(json.loads(rp.read_text(encoding="utf-8")).get("episode_id", Path(d).name))] = Path(d)
            except Exception:  # noqa: BLE001
                ep_map[Path(d).name] = Path(d)
        else:
            ep_map[Path(d).name] = Path(d)

    for ep_id, ep_obj in (gold_raw.get("episodes") or {}).items():
        ep_dir = ep_map.get(ep_id)
        if ep_dir is None:
            continue
        mp4 = ep_dir / "lerobot_v3" / "videos" / "observation.images.ego" / "chunk-000" / "file-000.mp4"
        if not mp4.exists():
            continue
        cap = cv2.VideoCapture(str(mp4))
        if not cap.isOpened():
            continue
        imgs: dict[str, str] = {}
        try:
            for hf in ep_obj.get("hand_frames", []):
                fi = int(hf["frame_idx"])
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                h, w = bgr.shape[:2]
                if w > 540:
                    nh = max(2, round(h * (540.0 / w)))
                    bgr = cv2.resize(bgr, (540, nh), interpolation=cv2.INTER_AREA)
                ok_enc, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                if ok_enc:
                    imgs[str(fi)] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        finally:
            cap.release()
        out[ep_id] = imgs
    return out


def write_blind_annotator_html(
    gold_json_path: Path,
    out_html: Path,
    *,
    episode_dirs: list[Path] | None = None,
) -> Path:
    """Emit a self-contained offline HTML5 blind-labeling UI with embedded frames & clickable wrist markers (G05/G18)."""
    gold_raw = json.loads(Path(gold_json_path).read_text(encoding="utf-8"))
    frame_imgs = _extract_sampled_frames_b64(episode_dirs, gold_raw)
    template = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><title>Screu EgoAnnotate Blind Gold Calibrator (G05/G18)</title>
<style>
body{background:#0b0d10;color:#e8ecef;font-family:ui-sans-serif,system-ui,sans-serif;margin:0;padding:24px;}
.card{background:#141820;border:1px solid #252c38;border-radius:10px;padding:18px;margin-bottom:16px;}
.row{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start;}
button{background:#e8ecef;color:#0b0d10;border:none;border-radius:6px;padding:8px 14px;font-weight:600;cursor:pointer;margin:0 6px 6px 0;}
button.sec{background:#252c38;color:#e8ecef;}
button.act{background:#2563eb;color:#fff;outline:2px solid #93c5fd;}
canvas{border:1px solid #303846;border-radius:8px;cursor:crosshair;max-width:100%;background:#000;}
.meta{color:#9aa4b2;font-size:13px;}
.pill{display:inline-block;padding:3px 8px;border-radius:99px;background:#202733;margin:0 6px 6px 0;font-size:12px;}
</style></head><body>
<h2>Screu EgoAnnotate — Blind Human Gold Calibrator (G05 &amp; G18)</h2>
<p class="meta">Click directly on the video frame to mark wrists without seeing pipeline predictions. Exports exact <code>ego_gold_v1</code> JSON and <code>chirality_labels.csv</code>.</p>
<div class="card">
  <div>
    <b>Click Mode:</b>
    <button id="m_wr" class="act" onclick="setMode('right',true)">1: Wearer Right</button>
    <button id="m_wl" class="sec" onclick="setMode('left',true)">2: Wearer Left</button>
    <button id="m_br" class="sec" onclick="setMode('right',false)">3: Bystander Hand</button>
    <button class="sec" onclick="clearHands()">Clear Frame Wrists</button>
  </div>
  <div id="status" class="meta" style="margin:10px 0;"></div>
  <div class="row">
    <div><canvas id="cv" width="540" height="304"></canvas></div>
    <div style="min-width:260px;flex:1;">
      <div id="marks"></div>
      <div style="margin:12px 0;">
        <label><input id="chk_c" type="checkbox" onchange="toggleContact(this.checked)"/> Active Hand-Object Contact on this frame</label>
      </div>
      <div>
        <button class="sec" onclick="step(-1)">&larr; Prev Frame (A)</button>
        <button onclick="step(1)">Next Frame (D) &rarr;</button>
        <button class="sec" onclick="stepEp(1)">Next Episode</button>
      </div>
      <div id="caps" style="margin-top:16px;"></div>
    </div>
  </div>
</div>
<div class="card">
  <button onclick="downloadGold()">Download gold_set_labeled.json (G18)</button>
  <button class="sec" onclick="downloadChiralityCsv()">Download chirality_labels.csv (G05)</button>
</div>
<script>
const GOLD = __GOLD_JSON__;
const IMGS = __IMGS_JSON__;
const EP_IDS = Object.keys(GOLD.episodes || {});
let ei = 0, fi = 0, mode = {side:'right', wearer:true};
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let curImg = null;

function setMode(side, wearer){
  mode = {side, wearer};
  document.getElementById('m_wr').className = (wearer && side==='right') ? 'act' : 'sec';
  document.getElementById('m_wl').className = (wearer && side==='left') ? 'act' : 'sec';
  document.getElementById('m_br').className = (!wearer) ? 'act' : 'sec';
}
function curEp(){ const id = EP_IDS[ei]; return {id, obj: (GOLD.episodes || {})[id]}; }
function draw(){
  const {id, obj} = curEp(); if(!obj) return;
  const hf = (obj.hand_frames || [])[fi]; if(!hf) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  if(curImg && curImg.complete && curImg.naturalWidth){ ctx.drawImage(curImg, 0, 0, cv.width, cv.height); }
  else { ctx.fillStyle='#111'; ctx.fillRect(0,0,cv.width,cv.height); ctx.fillStyle='#9aa4b2'; ctx.fillText('Frame ' + hf.frame_idx + ' (no embedded preview)', 18, 28); }
  for(const h of (hf.hands || [])){
    const x = h.wrist_xy_norm[0] * cv.width, y = h.wrist_xy_norm[1] * cv.height;
    ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI*2);
    ctx.fillStyle = !h.wearer ? '#f59e0b' : (h.side==='right' ? '#22c55e' : '#38bdf8');
    ctx.fill(); ctx.strokeStyle='#000'; ctx.lineWidth=2; ctx.stroke();
    ctx.fillStyle='#fff'; ctx.font='12px sans-serif'; ctx.fillText((h.wearer?'W-':'B-')+h.side[0].toUpperCase(), x+10, y+4);
  }
  document.getElementById('marks').innerHTML = '<b>Marked Wrists:</b><br/>' + ((hf.hands||[]).map(h =>
    `<span class="pill">${h.wearer?'Wearer':'Bystander'} ${h.side} (${h.wrist_xy_norm[0].toFixed(3)}, ${h.wrist_xy_norm[1].toFixed(3)})</span>`
  ).join('') || '<span class="meta">None (click on frame)</span>');
}
function render(){
  const {id, obj} = curEp();
  if(!obj){ document.getElementById('status').innerText = 'No episodes in template.'; return; }
  const hfs = obj.hand_frames || []; const hf = hfs[fi];
  document.getElementById('status').innerText = `Episode: ${id} (${ei+1}/${EP_IDS.length}) | Frame idx: ${hf ? hf.frame_idx : '-'} (${fi+1}/${hfs.length})`;
  const cf = (obj.contact_frames || []).find(c => c.frame_idx === (hf && hf.frame_idx));
  document.getElementById('chk_c').checked = Boolean(cf && cf.contact);
  const src = (IMGS[id] || {})[String(hf ? hf.frame_idx : '')];
  if(src){ curImg = new Image(); curImg.onload = () => { cv.width = curImg.naturalWidth; cv.height = curImg.naturalHeight; draw(); }; curImg.src = src; }
  else { curImg = null; draw(); }
  const caps = obj.caption_ratings || [];
  document.getElementById('caps').innerHTML = caps.length ? ('<b>Caption Ratings (G18):</b>' + caps.map((c, idx) =>
    `<div style="margin-top:6px;font-size:12px;">[${c.segment_index}] ${c.caption} <label><input type="checkbox" ${c.correct?'checked':''} onchange="rateCap(${idx},this.checked)"/> Correct</label></div>`
  ).join('')) : '';
}
cv.addEventListener('click', e => {
  const {obj} = curEp(); if(!obj) return;
  const hf = (obj.hand_frames || [])[fi]; if(!hf) return;
  const r = cv.getBoundingClientRect();
  const x = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
  const y = Math.max(0, Math.min(1, (e.clientY - r.top) / r.height));
  hf.hands = hf.hands || [];
  if(mode.wearer){ hf.hands = hf.hands.filter(h => !(h.wearer && h.side === mode.side)); }
  hf.hands.push({wrist_xy_norm: [Number(x.toFixed(4)), Number(y.toFixed(4))], side: mode.side, wearer: mode.wearer});
  draw();
});
function clearHands(){ const {obj} = curEp(); if(obj && obj.hand_frames[fi]){ obj.hand_frames[fi].hands = []; draw(); } }
function toggleContact(v){ const {obj} = curEp(); if(!obj) return; const hf = obj.hand_frames[fi]; const cf = (obj.contact_frames||[]).find(c => c.frame_idx === hf.frame_idx); if(cf) cf.contact = Boolean(v); }
function rateCap(idx, v){ const {obj} = curEp(); if(obj && obj.caption_ratings[idx]) obj.caption_ratings[idx].correct = Boolean(v); }
function step(d){ const {obj} = curEp(); if(!obj) return; fi = Math.max(0, Math.min((obj.hand_frames||[]).length - 1, fi + d)); render(); }
function stepEp(d){ ei = (ei + d + EP_IDS.length) % Math.max(1, EP_IDS.length); fi = 0; render(); }
function downloadBlob(name, text, mime){ const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([text],{type:mime})); a.download=name; a.click(); }
function downloadGold(){ GOLD.blind = true; GOLD.schema_version = 'ego_gold_v1'; GOLD.schema = 'ego_gold_v1'; GOLD.label_status = 'human_blind_labelled'; downloadBlob('gold_set_labeled.json', JSON.stringify(GOLD, null, 2), 'application/json'); }
function downloadChiralityCsv(){
  let rows = ['clip_id,frame_idx,wrist_x_norm,true_side_of_wearer_hand_in_image'];
  for(const [id, obj] of Object.entries(GOLD.episodes || {})){
    for(const hf of (obj.hand_frames || [])){
      for(const h of (hf.hands || [])){ if(h.wearer){ rows.push(`${id},${hf.frame_idx},${h.wrist_xy_norm[0]},${h.side}`); } }
    }
  }
  downloadBlob('chirality_labels.csv', rows.join('\\n')+'\\n', 'text/csv');
}
document.addEventListener('keydown', e => {
  if(e.key==='a'||e.key==='ArrowLeft') step(-1);
  if(e.key==='d'||e.key==='ArrowRight') step(1);
  if(e.key==='1') setMode('right', true);
  if(e.key==='2') setMode('left', true);
  if(e.key==='3') setMode('right', false);
});
render();
</script></body></html>"""
    html_doc = template.replace("__GOLD_JSON__", json.dumps(gold_raw)).replace("__IMGS_JSON__", json.dumps(frame_imgs))
    out_p = Path(out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html_doc, encoding="utf-8")
    return out_p
