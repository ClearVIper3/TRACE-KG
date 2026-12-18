/* ============================================================
   TRACE-KG 前端逻辑：推理演示 / 实验看板 / 视图切换 / 图片灯箱
   ============================================================ */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    summary: null,
    presets: [],
    activePreset: null,
    busy: false,
    lastResult: null,
  };

  const REL_TARGET = {
    "作者": "作者", "撰写": "论文", "所属机构": "机构", "成员": "作者",
    "所在城市": "城市", "位于国家": "国家", "研究主题": "主题",
    "主题论文": "论文", "发表于": "会议", "收录论文": "论文", "引用": "论文",
  };

  const METHOD_COLOR = {
    "BFS": "blue", "A*(无启发)": "blue", "A*(手写h)": "blue", "MCTS": "blue",
    "A*(GA优化h)": "orange", "A*(无启发)+LLM": "aqua", "A*(GA h)+LLM": "aqua",
    "Hybrid": "yellow", "Hybrid(无启发)": "yellow", "TRACE-KG(全流水线)": "violet",
  };

  const esc = (s) => String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  const pct = (x, d = 1) => (x == null ? "—" : (Number(x) * 100).toFixed(d) + "%");
  const num = (x, d = 2) => (x == null ? "—" : Number(x).toFixed(d));
  const short = (s, n = 9) => { s = String(s || ""); return s.length <= n ? s : s.slice(0, n - 1) + "…"; };

  /* ------------------------------------------------------------ 视图切换 */
  function switchView(name, updateHash = true) {
    const valid = ["demo", "dashboard", "framework", "about"];
    if (!valid.includes(name)) name = "demo";
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + name));
    $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
    if (updateHash) history.replaceState(null, "", "#" + name);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function initNav() {
    $$(".nav-btn").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
    $$("[data-nav]").forEach((a) => a.addEventListener("click", (e) => {
      e.preventDefault(); switchView(a.dataset.nav);
    }));
    const initial = (location.hash || "#demo").replace("#", "");
    switchView(initial, false);
  }

  /* ------------------------------------------------------------ 灯箱与 Toast */
  function initLightbox() {
    const lb = $("#lightbox"), img = $("#lightbox-img");
    const open = (src) => { img.src = src; lb.classList.add("open"); lb.setAttribute("aria-hidden", "false"); };
    const close = () => { lb.classList.remove("open"); lb.setAttribute("aria-hidden", "true"); };
    document.addEventListener("click", (e) => {
      const card = e.target.closest(".fig-card");
      if (card) { const src = card.dataset.lightbox || (card.querySelector("img") || {}).src; if (src) open(src); }
    });
    $("#lightbox-close").addEventListener("click", (e) => { e.stopPropagation(); close(); });
    lb.addEventListener("click", (e) => { if (e.target === lb) close(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  }

  let toastTimer = null;
  function toast(msg, ms = 3200) {
    const t = $("#toast"); t.textContent = msg; t.classList.add("show");
    clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), ms);
  }

  /* ------------------------------------------------------------ 预设问题与控件 */
  function renderPresets() {
    const box = $("#preset-list");
    box.innerHTML = state.presets.map((p, i) => {
      const dot = p.search_eps > 0 ? "orange" : (p.gen_eps > 0 ? "violet" : (p.hops >= 4 ? "aqua" : ""));
      return `<button class="preset-item" data-idx="${i}">
        <span class="p-name"><span class="p-dot ${dot}"></span>${esc(p.name)}</span>
        <span class="p-desc">${esc(p.desc)}</span>
      </button>`;
    }).join("");
    $$(".preset-item", box).forEach((el) => el.addEventListener("click", () => {
      const p = state.presets[Number(el.dataset.idx)];
      applyPreset(p);
      runReason();
    }));
  }

  function applyPreset(p) {
    state.activePreset = p;
    $$(".preset-item").forEach((b, i) => b.classList.toggle("active", state.presets[i] === p));
    $("#q-input").value = p.question || "";
    $("#budget-select").value = String(p.budget || 25);
    $("#search-eps").value = String(p.search_eps || 0);
    $("#gen-eps").value = String(p.gen_eps || 0);
    $("#guard-toggle").checked = true;
    syncSliders();
    state.presetSeed = p.seed || 0;
  }

  function syncSliders() {
    $("#search-eps-val").textContent = Math.round(Number($("#search-eps").value) * 100) + "%";
    $("#gen-eps-val").textContent = Math.round(Number($("#gen-eps").value) * 100) + "%";
  }

  function initControls() {
    $("#search-eps").addEventListener("input", syncSliders);
    $("#gen-eps").addEventListener("input", syncSliders);
    $("#btn-run").addEventListener("click", runReason);
    $("#btn-reset").addEventListener("click", () => {
      const first = state.presets[0];
      if (first) { applyPreset(first); runReason(); }
    });
    $("#btn-unanswerable").addEventListener("click", () => {
      const u = state.summary && state.summary.unanswerable_preset;
      state.activePreset = null;
      $$(".preset-item").forEach((b) => b.classList.remove("active"));
      $("#q-input").value = (u && u.question) || "《不存在的论文（No.999）》这篇论文的作者来自哪个机构？";
      $("#budget-select").value = "25";
      $("#search-eps").value = "0";
      $("#gen-eps").value = "0.2";
      $("#guard-toggle").checked = true;
      state.presetSeed = 1;
      syncSliders();
      runReason();
    });
    $("#q-input").addEventListener("input", () => {
      $$(".preset-item").forEach((b) => b.classList.remove("active"));
      state.activePreset = null;
    });
  }

  /* ------------------------------------------------------------ 调用推理 API */
  async function runReason() {
    if (state.busy) return;
    const qtext = $("#q-input").value.trim();
    if (!qtext) { toast("请先选择示例或输入问题"); return; }
    const payload = {
      question: qtext,
      budget: Number($("#budget-select").value),
      search_eps: Number($("#search-eps").value),
      gen_eps: Number($("#gen-eps").value),
      guard: $("#guard-toggle").checked,
      seed: state.presetSeed || 0,
    };
    if (state.activePreset && state.activePreset.question === qtext) {
      payload.question_id = state.activePreset.qid;
      delete payload.question;
    }
    state.busy = true;
    const btn = $("#btn-run");
    btn.classList.add("loading"); btn.disabled = true;
    btn.querySelector(".btn-label").textContent = "推理中…";
    $("#result-root").innerHTML = `<div class="panel loading-box">
      <div class="loading-bar"><i></i></div>
      <div>正在执行：混合搜索 → 证据检索 → 解释生成 → claim 校验 → 置信校准…</div>
    </div>`;
    try {
      const resp = await fetch("/api/reason", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || ("HTTP " + resp.status));
      state.lastResult = data;
      renderResult(data);
    } catch (err) {
      $("#result-root").innerHTML = `<div class="panel error-box"><strong>推理失败：</strong>${esc(err.message)}<br>请确认服务已启动（uvicorn server.app:app --port 8000）。</div>`;
      toast("推理失败：" + err.message);
    } finally {
      state.busy = false;
      btn.classList.remove("loading"); btn.disabled = false;
      btn.querySelector(".btn-label").textContent = "开始推理";
    }
  }

  /* ------------------------------------------------------------ 结果渲染 */
  function confRing(conf) {
    const c = Math.max(0, Math.min(1, Number(conf) || 0));
    const r = 28, circ = 2 * Math.PI * r, off = circ * (1 - c);
    const color = c >= 0.8 ? "var(--aqua)" : (c >= 0.5 ? "var(--yellow)" : "var(--red)");
    return `<div class="conf-ring">
      <svg width="68" height="68" viewBox="0 0 68 68">
        <circle class="ring-bg" cx="34" cy="34" r="${r}" fill="none" stroke-width="6"></circle>
        <circle class="ring-fg" cx="34" cy="34" r="${r}" fill="none" stroke-width="6"
          stroke="${color}" stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${off.toFixed(1)}"></circle>
      </svg>
      <div class="ring-text">${Math.round(c * 100)}%</div>
    </div>`;
  }

  function renderPathSVG(r) {
    const ents = r.search.path_entities || [];
    const path = r.search.path || [];
    if (!ents.length) {
      return `<div class="hint" style="padding:14px 0">未找到可行推理路径（搜索未命中 / 问题不可答）。</div>`;
    }
    const n = ents.length;
    const W = Math.max(760, n * 168 + 30), H = 150;
    const pad = 58, step = (W - pad * 2) / Math.max(1, n - 1);
    const bw = Math.min(142, Math.max(96, step - 38)), bh = 54, cy = 68;
    const types = [r.parsed.start_type || ""];
    for (let i = 0; i < path.length; i++) {
      types.push(REL_TARGET[path[i][0]] || (i === path.length - 1 ? r.parsed.answer_type : ""));
    }
    const colors = ["#2a78d6", "#2a78d6", "#1baf7a", "#eb6834", "#6250d6"];
    let s = `<svg class="path-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="推理路径">`;
    s += `<defs><marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#8a8984"/></marker></defs>`;
    for (let i = 0; i < n; i++) {
      const x = pad + i * step;
      const isStart = i === 0, isEnd = i === n - 1;
      const col = isEnd ? "#6250d6" : (isStart ? "#2a78d6" : colors[Math.min(i, colors.length - 1)]);
      const fill = isEnd ? "#efedfb" : (isStart ? "#eaf2fc" : "#ffffff");
      const stroke = isEnd ? "#6250d6" : (isStart ? "#2a78d6" : (i === 1 ? "#2a78d6" : (i === 2 ? "#1baf7a" : "#eb6834")));
      s += `<rect x="${(x - bw / 2).toFixed(1)}" y="${cy - bh / 2}" width="${bw}" height="${bh}" rx="11" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>`;
      s += `<text x="${x}" y="${cy + 4}" text-anchor="middle" font-size="11.5" fill="#121211" font-family="-apple-system,PingFang SC,sans-serif">${esc(short(ents[i], 10))}</text>`;
      s += `<text x="${x}" y="${cy + bh / 2 + 18}" text-anchor="middle" font-size="10" fill="#86857f">${esc(types[i] || "")}</text>`;
      if (i < n - 1) {
        const x1 = x + bw / 2 + 5, x2 = x + step - bw / 2 - 6;
        s += `<line x1="${x1}" y1="${cy}" x2="${x2}" y2="${cy}" stroke="#8a8984" stroke-width="1.5" marker-end="url(#arr)"/>`;
        const mx = (x1 + x2) / 2;
        s += `<text x="${mx}" y="${cy - 12}" text-anchor="middle" font-size="10.5" fill="#4e4d49" style="paint-order:stroke;stroke:#ffffff;stroke-width:5px">${esc(path[i][0])}</text>`;
      }
    }
    s += `</svg>`;
    return s;
  }

  function renderEvidence(r) {
    const steps = (r.evidence && r.evidence.steps) || [];
    if (!steps.length) {
      return `<div class="hint" style="padding:8px 0">未检索到证据（搜索未找到路径，或问题不可答）。</div>`;
    }
    const totalCand = r.evidence.n_candidates, totalKept = r.evidence.n_kept, totalFiltered = r.evidence.filtered;
    let html = `<div class="pruned-row" style="margin-top:0;margin-bottom:10px">
      <span class="pruned-chip">候选 ${totalCand}</span>
      <span class="pruned-chip">保留 ${totalKept}</span>
      <span class="pruned-chip">过滤 ${totalFiltered}</span>
      <span class="hint">检索：BM25 + hashed TF-IDF → 对比重排 → 相对阈值 δ=0.4</span>
    </div>`;
    steps.forEach((st) => {
      const kept = (st.candidates || []).filter((c) => c.kept);
      const filtered = (st.candidates || []).filter((c) => !c.kept);
      const allScores = (st.candidates || []).map((c) => c.score);
      const smin = Math.min(...allScores), smax = Math.max(...allScores);
      const barW = (s) => (smax - smin < 1e-6 ? 100 : Math.max(5, Math.min(100, ((s - smin) / (smax - smin)) * 100)));
      html += `<div class="step-block">
        <div class="step-q">
          <div class="sq-left">第 ${st.step + 1} 步 · 当前实体 <strong>${esc(short(st.current, 16))}</strong> · 查询「${esc(short(st.query, 30))}」</div>
          <span class="hint">保留 ${kept.length} / 候选 ${st.candidates.length}</span>
        </div>
        <div class="evidence-cards">
          ${kept.map((c) => `
            <div class="ev-card ${c.is_noise ? "noise" : ""}">
              <div class="ev-top">
                <span class="ev-id">${esc(c.doc_id)}</span>
                <span class="ev-score">相关度 ${barW(c.score).toFixed(0)}</span>
              </div>
              <div class="ev-text">${esc(c.text)}</div>
              <div class="ev-bar"><i style="width:${barW(c.score).toFixed(0)}%"></i></div>
              <div class="claim-meta">${c.is_noise
                ? `<span class="chip orange" style="font-size:10px;padding:1px 6px">构造噪声（对照标注）</span>`
                : `<span class="chip aqua" style="font-size:10px;padding:1px 6px">干净事实</span>`}</div>
            </div>`).join("")}
        </div>
        ${filtered.length ? `<details class="filtered-details">
          <summary>查看被过滤的 ${filtered.length} 篇候选（低分 / 噪声）</summary>
          <div class="filtered-grid">
            ${filtered.map((c) => `<div class="filtered-item"><b>${esc(c.doc_id)}</b> · 相关度 ${barW(c.score).toFixed(0)}${c.is_noise ? " · 噪声" : ""}<br>${esc(short(c.text, 46))}</div>`).join("")}
          </div>
        </details>` : ""}
      </div>`;
    });
    return html;
  }

  function renderClaims(r) {
    const claims = r.claims || [];
    const methods = (r.verification && r.verification.repair_methods) || [];
    const repaired = r.repaired_claims || [];
    if (!claims.length) {
      return `<div class="hint" style="padding:8px 0">生成器未产生结构化 claim（无路径时直接拒答）。</div>`;
    }
    let ji = 0, html = "";
    claims.forEach((c, i) => {
      const m = methods[i] || "保留";
      const isUnresolved = m.startsWith("未修复");
      const fixed = isUnresolved ? null : repaired[ji++];
      const bad = !!c.hallucinated;
      const dot = bad ? (fixed ? "warn" : "bad") : "ok";
      const chips = [];
      if (c.kg_exact) chips.push(`<span class="badge green" style="font-size:10.5px;padding:2px 6px">KG 精确匹配</span>`);
      if (c.grounded) chips.push(`<span class="badge blue" style="font-size:10.5px;padding:2px 6px">证据支撑</span>`);
      else if (!bad) chips.push(`<span class="badge yellow" style="font-size:10.5px;padding:2px 6px">仅 KG 支撑 · 证据未命中</span>`);
      if (bad) chips.push(`<span class="badge red" style="font-size:10.5px;padding:2px 6px">检测为幻觉${c.corruption ? " · " + esc(c.corruption) : ""}</span>`);
      if (c.evidence_score > 0) chips.push(`<span class="cm">证据分 ${num(c.evidence_score, 2)}</span>`);
      if (c.evidence_doc) chips.push(`<span class="cm">最佳证据 ${esc(c.evidence_doc)}</span>`);
      if (c.evidence_exact) chips.push(`<span class="cm">证据精确匹配</span>`);
      html += `<div class="claim-row">
        <span class="claim-dot ${dot}"></span>
        <div class="claim-main">
          <div class="claim-text ${bad ? "repaired" : ""}">${esc(c.text || "")}</div>
          <div class="claim-meta">${chips.join("")}<span class="cm">修正动作：${esc(m)}</span></div>
          ${fixed && m !== "保留" ? `<div class="claim-fixed"><b>修正后（${esc(m)}）：</b>${esc(fixed.text)}</div>` : ""}
          ${isUnresolved ? `<div class="claim-fixed" style="background:var(--red-soft);color:#8d2626"><b>未修复：</b>证据不足，该 claim 已被丢弃。</div>` : ""}
        </div>
      </div>`;
    });
    return html;
  }

  function renderTrace(r) {
    const tr = r.trace;
    if (!tr) return "";
    const expanded = tr.expanded || [];
    const pruned = tr.pruned || [];
    const sourceLabel = { rule: "规则拦截", llm_veto: "LLM 硬否决", llm_soft: "LLM 软惩罚", replay: "回放分支" };
    const counts = {};
    pruned.forEach((p) => { const k = p.source || "other"; counts[k] = (counts[k] || 0) + 1; });
    const chips = Object.entries(counts).map(([k, v]) => `<span class="pruned-chip">${sourceLabel[k] || k} ${v}</span>`).join("");
    const rows = expanded.slice(0, 30).map((e, i) => `<tr>
      <td class="num">${i + 1}</td><td>${esc(short(e.entity, 26))}</td><td>${esc(e.type)}</td>
      <td class="num">${e.depth}</td><td class="num">${num(e.g, 2)}</td><td class="num">${num(e.h, 3)}</td>
      <td class="num">${num(e.f, 3)}</td><td class="num">${num(e.ml_p, 3)}</td><td class="num">${num(e.llm_s, 3)}</td>
    </tr>`).join("");
    return `<div class="pruned-row"><span class="p-label">剪枝记录：</span>${chips || '<span class="hint">无</span>'}</div>
      <details class="trace-details">
        <summary>展开搜索轨迹（已扩展 ${expanded.length} 个节点 / 记录 ${pruned.length} 条被剪枝边）</summary>
        <div class="trace-table-wrap"><table class="data-table">
          <thead><tr><th>#</th><th>实体</th><th>类型</th><th class="num">深度</th><th class="num">g</th><th class="num">h</th><th class="num">f</th><th class="num">ML P</th><th class="num">LLM 分</th></tr></thead>
          <tbody>${rows}</tbody>
        </table></div>
        ${expanded.length > 30 ? `<div class="hint">仅显示前 30 条；完整轨迹见 API 返回 trace。</div>` : ""}
      </details>`;
  }

  function renderResult(r) {
    const conf = (r.confidence && r.confidence.calibrated) || 0;
    const abstain = !!r.abstain;
    const answer = abstain ? "证据不足，无法回答" : (r.answer || "—");
    const badges = [];
    if (r.search.guard_enabled) badges.push(`<span class="badge blue">LLM 护栏 ON</span>`);
    else if (r.request && r.request.search_eps > 0) badges.push(`<span class="badge red">LLM 护栏 OFF</span>`);
    if (r.search.stats && r.search.stats.replay_used) badges.push(`<span class="badge violet">已回放隔离分支</span>`);
    if (r.generation.hallucination_injected) badges.push(`<span class="badge orange">检测到生成幻觉${r.generation.corruption_note ? " · " + esc(r.generation.corruption_note) : ""}</span>`);
    if (r.verification.repaired > 0) badges.push(`<span class="badge green">已修正 ${r.verification.repaired} 条 claim</span>`);
    if (abstain) badges.push(`<span class="badge red">拒答 / abstain</span>`);

    const showCompare = r.generation.hallucination_injected || r.verification.repaired > 0 ||
      (r.generation.raw_answer !== r.answer) || (abstain && r.generation.raw_answer);
    const stats = r.search.stats || {};
    const guardBits = [];
    if (stats.llm_calls) guardBits.push(`LLM 调用 ${stats.llm_calls}`);
    if (stats.llm_veto) guardBits.push(`硬否决 ${stats.llm_veto}`);
    if (stats.llm_soft_veto) guardBits.push(`软否决 ${stats.llm_soft_veto}`);
    if (stats.llm_disagree) guardBits.push(`双检分歧 ${stats.llm_disagree}`);
    if (stats.replayed_edges) guardBits.push(`回放边 ${stats.replayed_edges}`);
    if (stats.quarantine_size) guardBits.push(`隔离 ${stats.quarantine_size}`);

    let html = `
      <div class="panel answer-card">
        <div class="answer-top">
          <div>
            <div class="answer-label">最终答案 · TRACE-KG</div>
            <div class="answer-main">
              <span class="answer-value ${abstain ? "abstain" : ""}">${esc(answer)}</span>
            </div>
            <div class="answer-question">${esc(r.question)}</div>
            <div class="answer-badges">${badges.join("")}</div>
          </div>
          <div class="conf-box">
            ${confRing(conf)}
            <div class="conf-meta">
              <strong>校准置信度 · ${esc(r.confidence.level)}</strong>
              LLM 路径分 ${num(r.confidence.llm_path_score, 2)}<br>
              证据支撑 ${Math.round((r.confidence.evidence_support || 0) * 100)}%
            </div>
          </div>
        </div>
      </div>`;

    if (showCompare) {
      const rawAns = r.generation.raw_answer == null ? "未作答" : r.generation.raw_answer;
      html += `<div class="compare-card">
        <h3>${r.generation.hallucination_injected ? "幻觉注入与校验修正" : "生成结果与校验结果对比"}
          <span class="chip ${r.verification.repaired > 0 ? "aqua" : "orange"}">修正 ${r.verification.repaired} 条 · 未修复 ${r.verification.unresolved} 条</span></h3>
        <div class="compare-grid">
          <div class="compare-side raw">
            <div class="c-label">原始生成（未校验）</div>
            <div class="c-answer">${esc(rawAns)}</div>
            <div class="c-text">${esc(r.generation.raw_text || "（无输出）")}</div>
          </div>
          <div class="compare-side fixed">
            <div class="c-label">校验 + 修正后</div>
            <div class="c-answer">${esc(abstain ? "拒答（证据不足）" : r.answer)}</div>
            <div class="c-text">${esc(r.generation.final_text || "")}</div>
          </div>
        </div>
      </div>`;
    }

    html += `<div class="panel section-card">
      <div class="section-head">
        <h3><span class="num blue">1</span>推理路径与搜索轨迹</h3>
        <span class="hint">${esc(r.search.method)} · 预算 ${r.request && r.request.budget != null ? r.request.budget : 25} · ${num(r.timing.total_ms, 1)} ms</span>
      </div>
      <div class="section-body">
        <div class="path-wrap">${renderPathSVG(r)}</div>
        <div class="path-stats">
          <div class="stat-tile"><div class="s-val">${r.search.expanded}</div><div class="s-lab">扩展节点</div></div>
          <div class="stat-tile"><div class="s-val">${r.search.steps}</div><div class="s-lab">推理步数</div></div>
          <div class="stat-tile"><div class="s-val">${Math.round((r.search.redundant_ratio || 0) * 100)}%</div><div class="s-lab">冗余扩展占比</div></div>
          <div class="stat-tile"><div class="s-val">${num(r.timing.search_ms, 2)}</div><div class="s-lab">搜索耗时 ms</div></div>
          <div class="stat-tile"><div class="s-val">${num(r.timing.total_ms, 1)}</div><div class="s-lab">端到端耗时 ms</div></div>
        </div>
        ${guardBits.length ? `<div class="pruned-row"><span class="p-label">护栏统计：</span>${guardBits.map((x) => `<span class="pruned-chip">${esc(x)}</span>`).join("")}</div>` : ""}
        ${renderTrace(r)}
      </div>
    </div>`;

    html += `<div class="panel section-card">
      <div class="section-head">
        <h3><span class="num violet">2</span>对比式证据检索</h3>
        <span class="hint">margin 重排 + 相对阈值过滤 · 证据 ${r.evidence.n_kept}/${r.evidence.n_candidates}</span>
      </div>
      <div class="section-body">${renderEvidence(r)}</div>
    </div>`;

    html += `<div class="panel section-card">
      <div class="section-head">
        <h3><span class="num" style="background:var(--aqua)">3</span>claim 级事实校验与修正</h3>
        <span class="hint">检出幻觉 ${r.verification.n_hallucinated} / ${r.verification.n_claims} · 证据支撑率 ${Math.round((r.verification.grounding_rate || 0) * 100)}%</span>
      </div>
      <div class="section-body">
        <div class="path-stats" style="grid-template-columns:repeat(4,1fr);margin-top:0;margin-bottom:10px">
          <div class="stat-tile"><div class="s-val">${r.verification.n_claims}</div><div class="s-lab">claims</div></div>
          <div class="stat-tile"><div class="s-val">${r.verification.n_hallucinated}</div><div class="s-lab">检出幻觉</div></div>
          <div class="stat-tile"><div class="s-val">${r.verification.repaired}</div><div class="s-lab">已修正</div></div>
          <div class="stat-tile"><div class="s-val">${r.verification.unresolved}</div><div class="s-lab">未修复</div></div>
        </div>
        ${renderClaims(r)}
        <div class="final-text"><strong>最终解释：</strong>${esc(r.generation.final_text || "")}</div>
      </div>
    </div>`;

    $("#result-root").innerHTML = html;
  }

  /* ------------------------------------------------------------ 看板渲染 */
  function tableHTML(title, headers, rows, numCols = [], highlightPred = null) {
    const thead = headers.map((h, i) => `<th class="${numCols.includes(i) ? "num" : ""}">${esc(h)}</th>`).join("");
    const tbody = rows.map((row) => {
      const cls = highlightPred && highlightPred(row) ? "highlight" : "";
      const tds = row.map((c, i) => `<td class="${numCols.includes(i) ? "num" : ""}">${c}</td>`).join("");
      return `<tr class="${cls}">${tds}</tr>`;
    }).join("");
    return `<div class="table-title">${esc(title)}</div><table class="data-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table>`;
  }

  function mName(m) {
    return `<span class="mname"><i class="${METHOD_COLOR[m] || "blue"}"></i>${esc(m)}</span>`;
  }

  function renderDashboard() {
    const s = state.summary; if (!s) return;
    const m = s.main, guard = s.guard, fs = s.fewshot, rag = s.rag, fc = s.factcheck, abl = s.ablation;

    /* KPI */
    const full = m.full_pipeline || {};
    const bfs = (m.methods || []).find((x) => x.method === "BFS") || {};
    const guardFull = (guard.variants["TRACE-KG Guard"] || []).find((x) => Math.abs(x.eps - 0.4) < 1e-6) || {};
    const guardPlain = (guard.variants["Hybrid(无护栏)"] || []).find((x) => Math.abs(x.eps - 0.4) < 1e-6) || {};
    const ragNames = Object.keys(rag.test || {});
    const ragPlain = rag.test[ragNames[0]] || {}, ragFull = rag.test[ragNames[ragNames.length - 1]] || {};
    const confCurve = (fs.confidence.curves || []);
    const conf0 = confCurve[0] || {}, confLast = confCurve[confCurve.length - 1] || {};
    const struct25 = (fs.structural.budgets || {})["25"] || [];
    const s0 = struct25.find((x) => x.k === 0) || {}, s2 = struct25.find((x) => x.k === 2) || {};
    const kpis = [
      ["#2a78d6", `${s.graph.entities} / ${s.graph.triples}`, "图谱规模", "实体 / 三元组 · 11 种关系"],
      ["", pct(full.accuracy || 1, 0), "主测试准确率", `TRACE-KG 全流水线 · BFS 仅 ${pct(s.main.methods[0].accuracy, 1)}`],
      ["#1baf7a", num(full.avg_expanded, 1), "平均扩展节点", `较 BFS ${num(bfs.avg_expanded, 1)} 下降 ${Math.round((1 - full.avg_expanded / bfs.avg_expanded) * 100)}%`],
      ["#eb6834", pct(guardFull.accuracy || 1, 0), "护栏鲁棒性 ε=0.4", `无护栏仅 ${pct(guardPlain.accuracy, 1)} · 准确率不降`],
      ["#6250d6", pct(ragFull.top3_noise_pollution, 1), "证据噪声污染率", `通用 RAG ${pct(ragPlain.top3_noise_pollution, 1)} · 相对下降 ${Math.round((1 - ragFull.top3_noise_pollution / ragPlain.top3_noise_pollution) * 100)}%`],
      ["#eda100", num(confLast.ece, 3), "校准误差 ECE", `未校准 ${num(conf0.ece, 3)} · k=${confLast.k} 支持样例`],
    ];
    $("#dash-kpis").innerHTML = kpis.map(([c, v, lab, sub]) => `<div class="kpi" style="${c ? `--c:${c}` : ""}">
      <div class="k-val" style="${c ? `color:${c}` : ""}">${esc(v)}</div>
      <div class="k-lab">${esc(lab)}</div>
      <div class="k-sub">${esc(sub)}</div>
    </div>`).join("");

    /* main table */
    $("#table-main").innerHTML = tableHTML(
      "表 1 · 十种推理方式在测试集（72 题，预算 25）上的表现",
      ["方法", "准确率", "平均扩展", "平均步数", "冗余占比", "平均耗时 (ms)"],
      (m.methods || []).map((r) => [mName(r.method), pct(r.accuracy, 1), num(r.avg_expanded, 2), num(r.avg_steps, 2), pct(r.redundant_ratio, 1), num(r.avg_ms, 2)]),
      [1, 2, 3, 4, 5],
      (row) => String(row[0]).includes("TRACE-KG")
    );

    /* guard table */
    const epsPick = (arr, e) => (arr || []).find((x) => Math.abs(x.eps - e) < 1e-6) || {};
    const grows = Object.keys(guard.variants).map((name) => {
      const arr = guard.variants[name];
      const a = epsPick(arr, 0.2), b = epsPick(arr, 0.4);
      return [mName(name), pct(a.accuracy, 1), num(a.avg_expanded, 2), pct(a.none_rate, 1),
              pct(b.accuracy, 1), num(b.avg_expanded, 2), pct(b.none_rate, 1), (b.stats || {}).llm_veto ?? "—", (b.stats || {}).soft_veto ?? "—"];
    });
    $("#table-guard").innerHTML = tableHTML(
      "表 2 · 护栏消融：不同注入概率下的准确率、搜索代价与无解率",
      ["配置", "ε=0.2 准确率", "ε=0.2 扩展", "ε=0.2 无解率", "ε=0.4 准确率", "ε=0.4 扩展", "ε=0.4 无解率", "ε=0.4 硬否决", "ε=0.4 软否决"],
      grows, [1, 2, 3, 4, 5, 6, 7, 8], (row) => String(row[0]).includes("TRACE-KG")
    );

    /* fewshot structural + feature */
    const b25 = fs.structural.budgets["25"] || [], b12 = fs.structural.budgets["12"] || [];
    const fsRows = b25.map((r0) => {
      const r1 = b12.find((x) => x.k === r0.k) || {};
      return [`k=${r0.k}（${r0.k * 3} 题）`, pct(r0.accuracy, 1) + ` ± ${(r0.accuracy_std * 100).toFixed(1)}`, num(r0.avg_expanded, 2), pct(r1.accuracy, 1), num(r1.avg_expanded, 2)];
    });
    const feRows = (fs.feature.adapt_curves || []).map((r) => [`k=${r.k}`, pct(r.macro_f1, 1), pct(r.macro_recall, 1), pct(r.macro_precision, 1)]);
    feRows.unshift(["零样本（基分类器）", pct(fs.feature.base.macro_f1, 1), pct(fs.feature.base.macro_recall, 1), pct(fs.feature.base.macro_precision, 1)]);
    $("#table-fewshot").innerHTML =
      tableHTML("表 3 · 小样本结构统计校准（基模板 → 未见模板，实体不相交）",
        ["支持样例 k", "预算 25 准确率", "预算 25 扩展", "预算 12 准确率", "预算 12 扩展"], fsRows, [1, 2, 3, 4], (row) => String(row[0]) === "k=2（6 题）") +
      tableHTML("表 4 · 特征分布校准（节点级路径价值分类器，macro-F1）",
        ["配置", "macro-F1", "召回率", "精确率"], feRows, [1, 2, 3], () => false);

    /* confidence table */
    const confRows = (fs.confidence.curves || []).map((r) => [`k=${r.k}`, num(r.ece, 3), num(r.brier, 3), num(r.nll, 3), num(r.auroc, 3)]);
    $("#table-confidence").innerHTML = tableHTML(
      `表 5 · 置信度校准（${fs.confidence.regime.eps * 100}% 搜索幻觉，预算 ${fs.confidence.regime.budget}；正则 reg=${fs.confidence.best_reg}，dev 交叉验证选取）`,
      ["支持样例 k", "ECE ↓", "Brier ↓", "NLL ↓", "AUROC"], confRows, [1, 2, 3, 4], (row) => String(row[0]) === "k=16"
    );

    /* rag table */
    const ragRows = ragNames.map((name) => {
      const v = rag.test[name];
      return [mName(name), pct(v.top3_noise_pollution, 1), pct(v.gold_hit_rate, 1), num(v.mrr_at10, 3), num(v.avg_final_docs, 2), num(v.avg_filtered, 2)];
    });
    $("#table-rag").innerHTML = tableHTML(
      `表 6 · 对比式证据检索（192 个检索步；相对阈值 δ=${rag.chosen_delta}，候选 Hit@10=${pct(rag.test[ragNames[0]].candidate_hit10, 1)}）`,
      ["检索管线", "top-3 噪声污染率", "金标命中率", "MRR@10", "平均保留文档", "平均过滤候选"],
      ragRows, [1, 2, 3, 4, 5], (row) => String(row[0]).includes("TRACE-KG")
    );

    /* verifier table */
    const shortVer = {
      "无校验（直接输出生成结果）": "无校验",
      "仅证据校验（SupportHead+检索证据）": "仅证据校验",
      "仅KG精确核验": "仅 KG 核验",
      "TRACE-KG（证据+KG+修正回路）": "TRACE-KG",
    };
    const vcRows = Object.keys(fc.verifier_compare).map((name) => {
      const c = fc.verifier_compare[name].claims, a = fc.verifier_compare[name].answer;
      return [esc(shortVer[name] || name), pct(c.precision, 0), pct(c.recall, 0), pct(c.f1, 0), pct(a.accuracy_after, 1), pct(a.abstain_rate, 1), pct(c.grounding_rate_true_claims, 1)];
    });
    $("#table-verifier").innerHTML = tableHTML(
      "表 7 · 校验器对比（ε=0.2，72 题 / 15 条被篡改 claim）",
      ["校验方案", "精确率", "召回率", "F1", "修正后准确率", "拒答率", "证据支撑率"],
      vcRows, [1, 2, 3, 4, 5, 6], (row) => String(row[0]).includes("TRACE-KG")
    );

    /* unanswerable */
    const unRows = Object.keys(fc.unanswerable).map((eps) => {
      const u = fc.unanswerable[eps];
      return [`ε=${eps}`, pct(u.naive_fabrication_rate, 1), pct(u.verified_answer_rate, 1), pct(u.verified_abstain_rate, 1), u.n_flagged_claims];
    });
    $("#table-unanswerable").innerHTML = tableHTML(
      "表 8 · 不可答问题（24 题，虚构起点）：无校验编造 vs TRACE-KG 拒答",
      ["生成幻觉 ε", "无校验编造率", "TRACE-KG 作答率", "TRACE-KG 拒答率", "检出 claim 数"],
      unRows, [1, 2, 3, 4], () => false
    );

    /* ablation */
    const cfgRows = Object.keys(abl.configs).map((name) => {
      const c = abl.configs[name];
      const falseRate = c.claim_false_rate != null ? pct(c.claim_false_rate, 1) : "—";
      const ground = c.avg_grounding != null ? pct(c.avg_grounding, 1) : "—";
      const ms = c.total_ms != null ? num(c.total_ms, 1) : "—";
      return [mName(name), pct(c.accuracy, 1), falseRate, ground, ms];
    });
    $("#table-ablation").innerHTML = tableHTML(
      "表 9 · 端到端组合消融（搜索 ε=0.2 + 生成 ε=0.2，72 题）",
      ["配置", "答案准确率", "生成 claim 错误率", "证据支撑率", "平均耗时 (ms)"],
      cfgRows, [1, 2, 3, 4], (row) => String(row[0]).includes("TRACE-KG")
    );
    const ec = abl.evidence_compare || {};
    const ecRows = Object.keys(ec).map((name) => [name === "generic_RAG" ? "通用 RAG（BM25 top-3）" : "对比式 RAG（重排 + δ 过滤）", pct(ec[name].grounding_rate, 1), pct(ec[name].noise_ratio, 1)]);
    $("#table-evidence-compare").innerHTML = tableHTML(
      "表 10 · 证据质量对 grounding 的影响（相同搜索路径与校验器）",
      ["证据来源", "真实 claim 证据支撑率", "证据噪声占比"], ecRows, [1, 2], (row) => String(row[0]).includes("对比式")
    );
  }

  /* ------------------------------------------------------------ 启动 */
  async function init() {
    initNav();
    initLightbox();
    initControls();
    syncSliders();
    try {
      const [sumResp, exResp] = await Promise.all([fetch("/api/summary"), fetch("/api/examples")]);
      if (sumResp.ok) state.summary = await sumResp.json();
      if (exResp.ok) {
        const ex = await exResp.json();
        state.presets = ex.presets || [];
      }
      if (!state.presets.length && state.summary) state.presets = state.summary.presets || [];
      renderPresets();
      if (state.summary) renderDashboard();
      if (state.presets.length) {
        const params = new URLSearchParams(location.search);
        let p = state.presets[0];
        if (params.get("qid")) p = state.presets.find((x) => x.qid === params.get("qid")) || p;
        applyPreset(p);
        if (params.has("search_eps")) $("#search-eps").value = params.get("search_eps");
        if (params.has("gen_eps")) $("#gen-eps").value = params.get("gen_eps");
        if (params.has("guard")) $("#guard-toggle").checked = params.get("guard") !== "0";
        if (params.has("seed")) state.presetSeed = Number(params.get("seed"));
        if (params.has("text")) {
          $("#q-input").value = params.get("text");
          state.activePreset = null;
          $$(".preset-item").forEach((b) => b.classList.remove("active"));
        }
        syncSliders();
        runReason();
      }
    } catch (err) {
      toast("加载数据失败：" + err.message);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
