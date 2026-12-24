"""E2 + E3. Extraction accuracy, hallucination and verifier validity on REAL LLM output.

  python -m eval.exp_extraction run        # sample papers, run 4 variants (pipeline / strict / heuristic / mock)
  python -m eval.exp_extraction judge      # LLM-as-judge labels every (paper, variant, field)
  python -m eval.exp_extraction human      # writes blinded sheet for YOU to label a subset -> judge validation
  python -m eval.exp_extraction analyze    # metrics, CIs, kappa  -> results/extraction.json
"""
import sys, copy, csv, json, random, hashlib, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from eval import harness as H
from eval.config import N_EXTRACTION_PAPERS, SEED, HUMAN_SUBSET

FIELDS = ["method", "dataset", "key_metric", "limitation"]
VARIANTS = ["pipeline", "strict", "heuristic", "mock"]
BLANK = {"not available", "n/a", "none", "unknown", "not mentioned", "not stated", "not specified", ""}

STRICT_FULL = """You are an information-extraction system. Use ONLY what the paper text below explicitly states.
Never infer, guess, or use outside knowledge. If a field is not explicitly stated, return exactly "Not available".

Paper text:
{text}

Fields: method (proposed technique), dataset (named dataset/benchmark used), key_metric (main number reported, with its metric name),
limitation (a limitation the authors state). For each field give a short supporting quote copied verbatim from the text.
Return ONLY JSON: {{"method":"","method_quote":"","dataset":"","dataset_quote":"","key_metric":"","key_metric_quote":"","limitation":"","limitation_quote":""}}"""

STRICT_ABS = """You are an information-extraction system. Use ONLY what the title and abstract explicitly state.
Never infer, guess, or use outside knowledge. If a field is not explicitly stated, return exactly "Not available".

Title: {title}
Abstract: {abstract}

Fields: method (proposed technique), dataset (named dataset/benchmark used), key_metric (main number reported, with its metric name),
limitation (a limitation the authors state).
Return ONLY JSON: {{"method":"","dataset":"","key_metric":"","limitation":""}}"""


def get_text(paper):
    """Same acquisition path as the pipeline (download, %PDF check, PyMuPDF first4+last2 pages)."""
    import requests
    from backend.agents.extraction import extract_text_from_pdf
    cache = H.RUNS / "texts" / (hashlib.md5(paper["id"].encode()).hexdigest() + ".txt")
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    if not (paper.get("pdf_url") and paper.get("full_text_available")):
        return ""
    try:
        r = requests.get(paper["pdf_url"], headers={"User-Agent": "Mozilla/5.0 (compatible; ResearchMindBot/1.0)"}, timeout=20)
        if r.status_code == 200 and r.content.startswith(b"%PDF"):
            t = extract_text_from_pdf(r.content)
            if t.strip():
                cache.parent.mkdir(exist_ok=True); cache.write_text(t, encoding="utf-8"); return t
    except Exception:
        pass
    return ""


def sample_papers(n, seed):
    rng = random.Random(seed); pool = {"ft": [], "abs": []}
    for d in H.topic_dirs():
        if (H.load_json(d / "meta.json") or {}).get("skipped_llm_stages"):
            continue            # only topics whose extraction already ran: the 'pipeline' variant is then served from cache for free
        for p in H.load_json(d / "state.json")["papers"]:
            if len(p.get("abstract", "")) < 200: continue
            pool["ft" if p.get("full_text_available") and p.get("pdf_url") else "abs"].append((d.name, p))
    for v in pool.values(): rng.shuffle(v)
    # over-sample full text candidates (some PDF downloads fail) ; trim after attempt
    return pool["ft"][: int(n * 1.6)], pool["abs"][: n]


def run():
    from backend.agents.extraction import _process_single_paper, _heuristic_extract, verify_grounding, _parse_json_from_llm
    from backend.clients.claude_client import ClaudeClient
    from backend.data.models import PaperMeta
    prov = H.require_real_llm("--allow-mock" in sys.argv); H.instrument()
    ft, ab = sample_papers(N_EXTRACTION_PAPERS // 2, SEED)
    real, mock = ClaudeClient(), ClaudeClient(); mock.provider, mock._client = "mock", None
    jobs = []
    # keep the first N/2 full-text papers whose PDF actually downloads
    n_ft = 0
    for slug, p in ft:
        if n_ft >= N_EXTRACTION_PAPERS // 2: break
        if get_text(p): jobs.append((slug, p)); n_ft += 1
    jobs += ab[: N_EXTRACTION_PAPERS - n_ft]
    print(f"{len(jobs)} papers ({n_ft} full-text, {len(jobs) - n_ft} abstract-only), provider={prov}")

    def one(job):
        slug, p = job; out = []
        text = get_text(p); meta = PaperMeta(**p)
        H.set_stage("extraction_pipeline")
        rec = _process_single_paper(copy.deepcopy(meta), real)          # the shipped code path, unchanged
        abstract_only = rec.abstract_only
        src = f"{p['title']}\n{p['abstract']}" if abstract_only else text[:12000]
        outs = {"pipeline": (dict(method=rec.method, dataset=rec.dataset, key_metric=rec.key_metric, limitation=rec.limitation),
                             rec.verification_status, rec.verification_notes)}
        # strict, extract-only prompt (ablation of the 'infer if not explicit' instruction)
        H.set_stage("extraction_strict")
        prompt = STRICT_ABS.format(title=p["title"], abstract=p["abstract"]) if abstract_only else STRICT_FULL.format(text=text[:12000])
        try:
            ex = _parse_json_from_llm(real.complete(prompt, "Extract only explicit facts.", 2000, 0.0))
        except Exception as e:
            ex = {f: "Not available" for f in FIELDS}
        st, notes = __import__("backend.agents.extraction", fromlist=["x"]).verify_grounding(ex, src, abstract_only)
        outs["strict"] = ({f: str(ex.get(f, "Not available")) for f in FIELDS}, st, notes)
        outs["heuristic"] = (_heuristic_extract(p["title"], p["abstract"]), "heuristic", "")
        H.set_stage("extraction_mock")
        mrec = _process_single_paper(copy.deepcopy(meta), mock)
        outs["mock"] = (dict(method=mrec.method, dataset=mrec.dataset, key_metric=mrec.key_metric, limitation=mrec.limitation),
                        mrec.verification_status, mrec.verification_notes)
        for v, (fields, status, notes) in outs.items():
            out.append(dict(key=f"{slug}|{p['id']}|{v}", paper=f"{slug}|{p['id']}", variant=v, abstract_only=abstract_only,
                            title=p["title"], source=src, fields=fields, status=status, notes=notes))
        return out

    with ThreadPoolExecutor(4) as ex_:
        rows = [r for o in ex_.map(one, jobs) for r in o]
    H.save_json(rows, H.RUNS / "extraction_outputs.json")
    log = H.llm_summary(H.LLM_LOG)
    H.save_json(log, H.RESULTS / "extraction_llm_usage.json")
    print("saved", len(rows), "records. LLM usage:", {k: (v["calls"], v["mock_fallback"]) for k, v in log.items()})


JUDGE = """You audit an information-extraction system. SOURCE TEXT (the only evidence allowed):
<<<
{src}
>>>
Below are several candidate extractions (sets S1, S2, ...) for this SAME paper, produced by different anonymous systems.
For EACH set and EACH field decide (a) has_info: does the SOURCE explicitly contain information for this field,
and (b) label, one of:
 "correct"     - value is stated in the source and accurate/specific
 "partial"     - partly right, or vague/incomplete, but not contradicted
 "unsupported" - gives specifics NOT in the source (invented, inferred from outside knowledge, generic filler) or contradicts it
 "abstain"     - value says the information is unavailable / not specified
Field definitions: method = proposed technique; dataset = dataset/benchmark/task data; key_metric = main quantitative result;
limitation = stated limitation/weakness.
{sets}
Return ONLY JSON keyed by set id, e.g. {{"S1": {{"method": {{"has_info": true, "label": "correct"}}, "dataset": {{...}}, "key_metric": {{...}}, "limitation": {{...}}}}, "S2": {{...}}}}"""


def judge():
    """One call per PAPER (all systems' outputs judged against one copy of the source text, in shuffled
    anonymous order) instead of one call per system: ~4x fewer input tokens."""
    from backend.agents.extraction import _parse_json_from_llm
    from backend.clients.claude_client import ClaudeClient
    H.require_real_llm("--allow-mock" in sys.argv); H.instrument()
    rows = H.load_json(H.RUNS / "extraction_outputs.json"); out = {}
    cli = ClaudeClient(); by_paper = {}
    for r in rows: by_paper.setdefault(r["paper"], []).append(r)
    rng = random.Random(SEED + 2)
    def one(item):
        paper, rs = item; rs = rs[:]; rng_local = random.Random(hash(paper) % 10**6); rng_local.shuffle(rs)
        ids = {f"S{i+1}": r for i, r in enumerate(rs)}
        sets = "\n".join(f"{sid}:\n" + "\n".join(f"  {f}: {r['fields'].get(f, '')}" for f in FIELDS) for sid, r in ids.items())
        for _ in range(2):
            try:
                with H.judge_model():
                    H.set_stage("judge_extraction")
                    j = _parse_json_from_llm(cli.complete(JUDGE.format(src=rs[0]["source"], sets=sets), "You are a strict, careful auditor.", 3000, 0.0))
                return [(r["key"], {f: j[sid][f] for f in FIELDS}) for sid, r in ids.items()]
            except Exception:
                continue
        return [(r["key"], None) for r in rs]
    with ThreadPoolExecutor(4) as ex:
        for res in ex.map(one, by_paper.items()):
            for k, v in res: out[k] = v
    bad = sum(v is None for v in out.values())
    H.save_json(out, H.RUNS / "extraction_judge.json")
    print(f"judged {len(out)} records in {len(by_paper)} calls ({bad} unparseable). Judge model: {__import__('os').environ.get('JUDGE_MODEL', 'same as generator')}")


def human():
    rows = H.load_json(H.RUNS / "extraction_outputs.json")
    rng = random.Random(SEED + 1)
    flat = [(r, f) for r in rows for f in FIELDS]
    pick = rng.sample(flat, min(HUMAN_SUBSET, len(flat)))
    key = {}
    with open(H.RESULTS / "extraction_human.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["row_id", "field", "value", "source_title", "source_excerpt_or_file", "human_label", "human_label_2(optional)"])
        for i, (r, f) in enumerate(pick):
            rid = f"R{i:03d}"; key[rid] = (r["key"], f)
            ex = r["source"][:1500].replace("\n", " ") if r["abstract_only"] else "FULL TEXT -> " + r["source"][:1500].replace("\n", " ")
            w.writerow([rid, f, r["fields"].get(f, ""), r["title"], ex, "", ""])
    H.save_json(key, H.RUNS / "extraction_human_key.json")
    print("Label eval/results/extraction_human.csv with: correct / partial / unsupported / abstain  (variant is hidden from you)")


def sources():
    """One text file per human-label row with the COMPLETE evidence the system saw (the CSV only shows 1,500 chars)."""
    rows = {r["key"]: r for r in H.load_json(H.RUNS / "extraction_outputs.json")}
    key = H.load_json(H.RUNS / "extraction_human_key.json"); out = H.RESULTS / "human_sources"; out.mkdir(exist_ok=True)
    for rid, (k, f) in key.items():
        r = rows[k]
        kind = "TITLE + ABSTRACT" if r["abstract_only"] else "FULL TEXT (the first 12,000 characters the system was given)"
        (out / f"{rid}.txt").write_text(f"ROW: {rid}\nFIELD: {f}\nVALUE TO LABEL: {r['fields'].get(f, '')}\nPAPER: {r['title']}\nEVIDENCE: {kind}\n\n==================== EVIDENCE ====================\n{r['source']}\n", encoding="utf-8")
    print(f"wrote {len(key)} files to {out}")


LABEL_TOOL = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Extraction labelling tool</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#fff;--fg:#1c1c1e;--mut:#6b6b70;--card:#f5f5f7;--line:#d8d8de;--acc:#1f4e79;--ok:#2e8b57;--warn:#c0762b;--bad:#9b2d30;--mark:#ffe58a}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--fg:#ececf0;--mut:#9a9aa3;--card:#222226;--line:#3a3a40;--acc:#7aa6c2;--mark:#6b5a10}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--fg)}
.wrap{max-width:980px;margin:0 auto;padding:16px}
.top{display:flex;gap:12px;align-items:center;flex-wrap:wrap;justify-content:space-between}
.bar{height:8px;background:var(--card);border-radius:4px;overflow:hidden;flex:1;min-width:140px}.bar>div{height:100%;background:var(--acc)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:12px 0}
.k{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut)}
.val{font-size:18px;font-weight:600;white-space:pre-wrap;word-break:break-word;border-left:4px solid var(--acc);padding-left:10px;margin-top:4px}
.def{color:var(--mut);font-size:13px;margin-top:6px}
#ev{white-space:pre-wrap;word-break:break-word;max-height:48vh;overflow:auto;font:13px/1.45 ui-monospace,Consolas,monospace;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px;margin-top:6px}
mark{background:var(--mark);color:inherit}
.btns{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
button,select,input{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:9px 12px;cursor:pointer}
.btns button{font-weight:600;padding:12px 6px}.btns button small{display:block;font-weight:400;color:var(--mut);font-size:11px}
.btns button.sel{outline:3px solid var(--acc);background:var(--card)}
.nav{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.flow{font-size:13px;color:var(--mut)} .flow b{color:var(--fg)}
.warn{background:#fff3cd;color:#664d03;padding:8px 12px;border-radius:8px;margin:8px 0;font-size:13px}
</style></head><body><div class="wrap">
<div class="top"><div><b>Extraction labelling</b> <span id="who" class="k"></span></div><div class="bar"><div id="prog"></div></div><div id="count" class="k"></div>
<select id="annot"><option value="1">Annotator 1 (all 100 rows)</option><option value="2">Annotator 2 (rows R060-R099 only)</option></select></div>
<div id="storewarn" class="warn" style="display:none">Progress cannot be saved in this browser: use Export before closing.</div>
<div class="card flow"><b>Decide in this order:</b> 1) value says "not available"/N/A &rarr; <b>Abstain</b> &nbsp; 2) any specific claim NOT in the evidence (or generic guess) &rarr; <b>Unsupported</b> &nbsp; 3) specific and matches &rarr; <b>Correct</b> &nbsp; 4) true but vague/incomplete &rarr; <b>Partial</b>. Use only the evidence shown, not what you know about the paper.</div>
<div class="card"><div class="k"><span id="rid"></span> &middot; field: <b id="field"></b> &middot; <span id="kind"></span></div>
<div class="k" style="margin-top:8px">Paper</div><div id="title"></div>
<div class="k" style="margin-top:10px">Value to label</div><div class="val" id="value"></div><div class="def" id="def"></div></div>
<div class="btns"><button data-l="correct">1 Correct<small>specific &amp; matches</small></button><button data-l="partial">2 Partial<small>true but vague</small></button>
<button data-l="unsupported">3 Unsupported<small>not in evidence</small></button><button data-l="abstain">4 Abstain<small>says not available</small></button></div>
<div class="card"><div class="nav"><span class="k">Evidence</span><input id="q" placeholder="find in evidence (highlights)" style="flex:1;min-width:160px"><span id="hits" class="k"></span></div><div id="ev"></div></div>
<div class="nav"><button id="prev">&larr; Back</button><button id="next">Next &rarr;</button><button id="unl">Next unlabelled</button><span style="flex:1"></span>
<button id="exp" style="background:var(--acc);color:#fff;border-color:var(--acc)">Export CSV</button></div>
<p class="k">Keys: 1-4 label (then auto-advance) &middot; &larr; &rarr; navigate &middot; Ctrl+F also works inside the evidence</p>
</div>
<script>
const DATA=__DATA__;
const DEFS={method:"Method = the technique the paper proposes or mainly uses.",dataset:"Dataset = the named dataset/benchmark the paper actually uses.",key_metric:"Key metric = the paper's main result, ideally with a number.",limitation:"Limitation = a weakness the authors state or clearly acknowledge ('future work' counts only if framed as a shortcoming). A limitation the model invented is Unsupported."};
const KEY="extraction_label_tool_v1"; let mem=null, canStore=true;
function load(){try{return JSON.parse(localStorage.getItem(KEY)||"null")}catch(e){canStore=false;return null}}
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){canStore=false;document.getElementById("storewarn").style.display="block"}}
let S=load()||{annot:"1",idx:{"1":0,"2":0},labels:{"1":{},"2":{}}};
if(!canStore)document.getElementById("storewarn").style.display="block";
const $=id=>document.getElementById(id);
function list(){return S.annot==="2"?DATA.filter(d=>parseInt(d.id.slice(1))>=60):DATA}
function cur(){const L=list();return L[Math.min(S.idx[S.annot],L.length-1)]}
function esc(s){return s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]))}
function render(){const L=list(),d=cur(),lab=S.labels[S.annot][d.id]||"";
 $("annot").value=S.annot;$("rid").textContent=d.id;$("field").textContent=d.field;$("kind").textContent=d.kind;$("title").textContent=d.title;
 $("value").textContent=d.value;$("def").textContent=DEFS[d.field]||"";
 const n=L.filter(x=>S.labels[S.annot][x.id]).length;$("prog").style.width=(100*n/L.length)+"%";$("count").textContent=n+" / "+L.length+" labelled - item "+(S.idx[S.annot]+1);
 document.querySelectorAll(".btns button").forEach(b=>b.classList.toggle("sel",b.dataset.l===lab));
 hl();}
function hl(){const d=cur(),q=$("q").value;let t=esc(d.evidence);
 if(q){const re=new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g,"\\$&").replace(/&/g,"&amp;"),"gi");let c=0;t=t.replace(re,m=>{c++;return "<mark>"+m+"</mark>"});$("hits").textContent=c+" match"+(c===1?"":"es")}else $("hits").textContent="";
 $("ev").innerHTML=t;const m=$("ev").querySelector("mark");if(m)m.scrollIntoView({block:"center"});}
function go(i){const L=list();S.idx[S.annot]=Math.max(0,Math.min(L.length-1,i));save();render();if(!$("q").value)$("ev").scrollTop=0}
function setL(l){const d=cur();S.labels[S.annot][d.id]=l;save();go(S.idx[S.annot]+1)}
document.querySelectorAll(".btns button").forEach(b=>b.onclick=()=>setL(b.dataset.l));
$("prev").onclick=()=>go(S.idx[S.annot]-1);$("next").onclick=()=>go(S.idx[S.annot]+1);
$("unl").onclick=()=>{const L=list();for(let k=1;k<=L.length;k++){const j=(S.idx[S.annot]+k)%L.length;if(!S.labels[S.annot][L[j].id]){go(j);return}}alert("Everything is labelled.")};
$("q").oninput=hl;$("annot").onchange=e=>{S.annot=e.target.value;save();render()};
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT"||e.target.tagName==="SELECT")return;
 const m={"1":"correct","2":"partial","3":"unsupported","4":"abstain"};if(m[e.key])setL(m[e.key]);else if(e.key==="ArrowRight")go(S.idx[S.annot]+1);else if(e.key==="ArrowLeft")go(S.idx[S.annot]-1)});
function q(v){v=(v==null?"":String(v));return /[",\n\r]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v}
$("exp").onclick=()=>{const L=list();const miss=L.filter(x=>!S.labels[S.annot][x.id]).length;
 if(miss&&!confirm(miss+" rows are still unlabelled. Export anyway?"))return;
 const head=["row_id","field","value","source_title","source_excerpt_or_file","human_label","human_label_2(optional)"];
 const rows=DATA.map(d=>[d.id,d.field,d.value,d.title,d.excerpt,S.annot==="1"?(S.labels["1"][d.id]||""):"",S.annot==="2"?(S.labels["2"][d.id]||""):(S.labels["2"][d.id]||"")]);
 const csv="\ufeff"+[head].concat(rows).map(r=>r.map(q).join(",")).join("\r\n");
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
 a.download=S.annot==="1"?"extraction_human.csv":"extraction_human_2.csv";document.body.appendChild(a);a.click();a.remove();};
render();
</script></body></html>"""


def labeler():
    """Build ONE self-contained HTML page for labelling: value + complete evidence, buttons, keyboard keys, autosave, CSV export."""
    outs = {r["key"]: r for r in H.load_json(H.RUNS / "extraction_outputs.json")}
    key = H.load_json(H.RUNS / "extraction_human_key.json")
    sheet = {r["row_id"]: r for r in H.read_csv_rows(H.RESULTS / "extraction_human.csv")}
    data = []
    for rid in sorted(key):
        k, f = key[rid]; r = outs[k]
        data.append(dict(id=rid, field=f, value=str(r["fields"].get(f, "")), title=r["title"],
                         kind="title + abstract only" if r["abstract_only"] else "FULL TEXT (first 12,000 characters the system saw)",
                         evidence=r["source"], excerpt=(sheet.get(rid) or {}).get("source_excerpt_or_file", "")))
    blob = json.dumps(data).replace("</", "<\\/")
    path = H.RESULTS / "label_tool.html"
    path.write_text(LABEL_TOOL.replace("__DATA__", blob), encoding="utf-8")
    print(f"wrote {path} ({len(data)} rows). Open it by double-clicking (Chrome or Edge).")


def parse_field_status(notes):
    out = {}
    for part in (notes or "").split("; "):
        m = re.match(r"Field '(\w+)'(.*)", part)
        if not m: continue
        f, rest = m.groups()
        if "not grounded" in rest or "partial match" in rest or "no supporting quote" in rest: out[f] = "unverified"
        elif "not found in full text" in rest: out[f] = "failed"
        else: out[f] = "verified"
    return out


def final_labels(rows, judged):
    lab = {}
    for r in rows:
        j = judged.get(r["key"])
        if j:
            for f in FIELDS:
                lab[(r["key"], f)] = dict(label=j[f]["label"], has_info=bool(j[f].get("has_info")), src="judge")
    hk, hp = H.load_json(H.RUNS / "extraction_human_key.json", {}), H.RESULTS / "extraction_human.csv"
    human_lab = {}
    if hp.exists():
        for rr in H.read_csv_rows(hp):
            if rr["human_label"].strip():
                human_lab[tuple(hk[rr["row_id"]])] = (rr["human_label"].strip().lower(), (rr.get("human_label_2(optional)") or "").strip().lower())
        hp2 = H.RESULTS / "extraction_human_2.csv"          # optional: exported by the second annotator with the labelling tool
        if hp2.exists():
            for rr in H.read_csv_rows(hp2):
                v2 = (rr.get("human_label_2(optional)") or "").strip().lower(); k_ = tuple(hk.get(rr["row_id"], ()))
                if v2 and k_ in human_lab:
                    human_lab[k_] = (human_lab[k_][0], v2)
    return lab, human_lab


def analyze():
    from sklearn.metrics import cohen_kappa_score
    rows = H.load_json(H.RUNS / "extraction_outputs.json"); judged = H.load_json(H.RUNS / "extraction_judge.json")
    lab, human_lab = final_labels(rows, judged)
    res = dict(n_papers=len({r["paper"] for r in rows}), n_abstract_only=len({r["paper"] for r in rows if r["abstract_only"]}), variants={}, verifier={})
    def stats(items):
        n = len(items); ans = [x for x in items if x["label"] != "abstain"]
        c = lambda L: sum(x["label"] == L for x in items)
        return dict(n=n, correct=c("correct") / max(1, n), partial=c("partial") / max(1, n), unsupported=c("unsupported") / max(1, n),
                    coverage=len(ans) / max(1, n),
                    precision=(sum(x["label"] == "correct" for x in ans) / len(ans)) if ans else float("nan"),
                    halluc_rate_of_answered=(sum(x["label"] == "unsupported" for x in ans) / len(ans)) if ans else float("nan"),
                    missed=sum(x["label"] == "abstain" and x["has_info"] for x in items) / max(1, n))
    for v in VARIANTS:
        for mode in ("all", "fulltext", "abstract"):
            for f in FIELDS + ["ALL"]:
                groups = {}
                for r in rows:
                    if r["variant"] != v or (mode == "fulltext" and r["abstract_only"]) or (mode == "abstract" and not r["abstract_only"]): continue
                    for ff in FIELDS:
                        if f in (ff, "ALL") and (r["key"], ff) in lab:
                            groups.setdefault(r["paper"], []).append(dict(lab[(r["key"], ff)]))
                if not groups: continue
                items = [x for g in groups.values() for x in g]; s = stats(items)
                for metric in ("correct", "unsupported"):
                    s[metric + "_ci"] = H.cluster_bootstrap(groups, lambda it, m=metric: sum(x["label"] == m for x in it) / max(1, len(it)), 500)[1:]
                res["variants"][f"{v}|{mode}|{f}"] = s
    # verifier validity (field level), variants that have notes
    for v in ("pipeline", "strict", "mock"):
        cm = dict(ver_ok=0, ver_bad=0, unv_ok=0, unv_bad=0)
        by_status = {"verified": [], "unverified": [], "failed": []}
        for r in rows:
            if r["variant"] != v: continue
            fs = parse_field_status(r["notes"])
            for f in FIELDS:
                L = lab.get((r["key"], f))
                if not L or L["label"] == "abstain" or f not in fs: continue
                bad = L["label"] == "unsupported"
                by_status[fs[f]].append(bad)
                cm[("ver" if fs[f] == "verified" else "unv") + ("_bad" if bad else "_ok")] += 1
        tot = sum(cm.values())
        flagged, bad_total = cm["unv_ok"] + cm["unv_bad"], cm["ver_bad"] + cm["unv_bad"]
        res["verifier"][v] = dict(cm, n=tot,
                                  false_assurance=cm["ver_bad"] / max(1, cm["ver_ok"] + cm["ver_bad"]),   # P(unsupported | verified)
                                  flag_precision=cm["unv_bad"] / max(1, flagged),                          # P(unsupported | flagged)
                                  flag_recall=cm["unv_bad"] / max(1, bad_total),
                                  base_rate=bad_total / max(1, tot),
                                  unsupported_by_status={k: (float(np.mean(b)) if b else None, len(b)) for k, b in by_status.items()})
    # record-level: status vs soundness
    rec = {}
    for r in rows:
        if r["variant"] not in ("pipeline", "strict"): continue
        ls = [lab.get((r["key"], f)) for f in FIELDS]
        if any(l is None for l in ls): continue
        rec.setdefault(r["variant"], {}).setdefault(r["status"], []).append(all(l["label"] != "unsupported" for l in ls))
    res["record_soundness_by_status"] = {v: {s: (float(np.mean(b)), len(b)) for s, b in d.items()} for v, d in rec.items()}
    # judge validation
    if human_lab:
        pairs = [(lab[k]["label"], h[0]) for k, h in human_lab.items() if k in lab and h[0] in ("correct", "partial", "unsupported", "abstain")]
        if pairs:
            res["judge_vs_human"] = dict(n=len(pairs), agreement=float(np.mean([a == b for a, b in pairs])),
                                         kappa=float(cohen_kappa_score([a for a, _ in pairs], [b for _, b in pairs])))
        p2 = [(h[0], h[1]) for h in human_lab.values() if h[1] in ("correct", "partial", "unsupported", "abstain")]
        if len(p2) >= 10:
            res["human_vs_human"] = dict(n=len(p2), kappa=float(cohen_kappa_score([a for a, _ in p2], [b for _, b in p2])))
    H.save_json(res, H.RESULTS / "extraction.json")
    for k in [f"{v}|all|ALL" for v in VARIANTS]:
        if k in res["variants"]:
            s = res["variants"][k]; print(f"{k:<22} correct={s['correct']:.2f} unsupported={s['unsupported']:.2f} coverage={s['coverage']:.2f}")


if __name__ == "__main__":
    {"run": run, "judge": judge, "human": human, "sources": sources, "labeler": labeler, "analyze": analyze}[sys.argv[1]]()
