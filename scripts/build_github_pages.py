"""Build standalone interactive GitHub Pages web demo at docs/index.html for RetentionIQ."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = ROOT / "outputs" / "model_evaluation.json"
DOCS_DIR = ROOT / "docs"


def build_pages() -> Path:
    eval_data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    data_json = json.dumps(eval_data).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RetentionIQ — Causal Uplift Decision & Production MLOps Platform</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #070b14;
      --panel: #101726;
      --panel-2: #161f33;
      --border: rgba(255,255,255,0.09);
      --text: #f3f4f6;
      --muted: #9ca3af;
      --emerald: #10b981;
      --blue: #38bdf8;
      --amber: #f59e0b;
      --violet: #a78bfa;
      --rose: #f43f5e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top left, rgba(56,189,248,0.12), transparent 38%), var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    header {{
      border-bottom: 1px solid var(--border);
      background: rgba(7, 11, 20, 0.9);
      backdrop-filter: blur(10px);
      position: sticky;
      top: 0;
      z-index: 20;
    }}
    .container {{ max-width: 1260px; margin: 0 auto; padding: 0 20px; }}
    .topbar {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; padding: 14px 0;
    }}
    h1 {{ margin: 0; font-size: 1.25rem; }}
    .sub {{ margin: 2px 0 0; font-size: 0.82rem; color: var(--muted); }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .badge {{
      padding: 4px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 600;
      border: 1px solid var(--border); background: var(--panel); text-decoration: none;
    }}
    .badge.ok {{ border-color: rgba(16,185,129,0.4); color: #34d399; background: rgba(16,185,129,0.12); }}
    .badge.blue {{ border-color: rgba(56,189,248,0.4); color: #38bdf8; background: rgba(56,189,248,0.12); }}
    .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; padding: 12px 0 8px; }}
    .tab-btn {{
      cursor: pointer; border: 1px solid var(--border); background: var(--panel);
      color: var(--muted); padding: 9px 15px; border-radius: 10px; font-size: 0.85rem; font-weight: 600;
    }}
    .tab-btn.active {{
      background: rgba(56,189,248,0.16); color: #38bdf8; border-color: rgba(56,189,248,0.5);
    }}
    main {{ padding: 20px 0 56px; }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 18px; }}
    .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; margin-bottom: 16px; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); gap: 16px; }}
    .kpi-label {{ font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-value {{ font-size: 1.55rem; font-weight: 700; margin-top: 6px; }}
    .kpi-sub {{ font-size: 0.78rem; color: #34d399; margin-top: 4px; }}
    h2 {{ font-size: 1.03rem; margin: 0 0 12px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; }}
    th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); }}
    .slider-row {{ display: flex; flex-wrap: wrap; gap: 18px; align-items: center; margin-bottom: 14px; }}
    .field {{ display: flex; flex-direction: column; gap: 5px; font-size: 0.82rem; color: var(--muted); }}
    input[type="number"], input[type="range"] {{
      background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 7px 10px;
    }}
    .banner {{
      padding: 12px 14px; border-radius: 10px; border: 1px solid var(--border); font-size: 0.86rem; margin-top: 10px;
    }}
    .banner.ok {{ background: rgba(16,185,129,0.12); border-color: rgba(16,185,129,0.45); color: #6ee7b7; }}
    .banner.warn {{ background: rgba(244,63,94,0.14); border-color: rgba(244,63,94,0.45); color: #fda4af; }}
    @media (max-width: 640px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <header>
    <div class="container topbar">
      <div>
        <h1>RetentionIQ — Causal Uplift Decision &amp; MLOps Platform</h1>
        <p class="sub">Interactive Web Demo · 64,000 Hillstrom RCT Records · S / T / X-Learner + TreeSHAP + A/B SRM + PSI Drift</p>
      </div>
      <div class="badges">
        <span class="badge ok">Champion: X-Learner (Qini 0.0806)</span>
        <span class="badge ok">ROI Lift: 77.9% → 128.0%</span>
        <a class="badge blue" href="https://github.com/doees/retention-iq-mlops" target="_blank">GitHub Repo ↗</a>
      </div>
    </div>
    <div class="container tabs">
      <button class="tab-btn active" onclick="switchTab('tab-qini', this)">1. Causal Uplift &amp; Qini Curves</button>
      <button class="tab-btn" onclick="switchTab('tab-roi', this)">2. Interactive Campaign ROI Simulator</button>
      <button class="tab-btn" onclick="switchTab('tab-ab', this)">3. A/B SRM Calculator &amp; Quadrants</button>
      <button class="tab-btn" onclick="switchTab('tab-mlops', this)">4. Production MLOps &amp; PSI Drift</button>
    </div>
  </header>

  <main class="container">
    <section id="tab-qini" class="tab-panel active">
      <div class="kpi-grid">
        <div class="card"><div class="kpi-label">RCT Dataset Scale</div><div class="kpi-value">64,000</div><div class="kpi-sub">48k Train / 16k Holdout Test</div></div>
        <div class="card"><div class="kpi-label">Champion Meta-Learner</div><div class="kpi-value">X-Learner</div><div class="kpi-sub">Qini 0.0806 · AUUC 0.5806</div></div>
        <div class="card"><div class="kpi-label">Targeted Campaign ROI</div><div class="kpi-value">128.0%</div><div class="kpi-sub">+50.1 pts vs Target-All (77.9%)</div></div>
        <div class="card"><div class="kpi-label">Promo Budget Saved</div><div class="kpi-value">-65.0%</div><div class="kpi-sub">Target Top 35% Persuadables</div></div>
      </div>
      <div class="grid-2">
        <div class="card"><h2>Cumulative Qini Gain Curves (16,000 Holdout Customers)</h2><div id="chart-qini" style="height:360px;"></div></div>
        <div class="card"><h2>Meta-Learner Uplift Benchmark</h2><div id="tbl-learners"></div></div>
      </div>
    </section>

    <section id="tab-roi" class="tab-panel">
      <div class="card">
        <h2>Interactive Budget Targeting &amp; ROI Simulator (Grounded on X-Learner Qini Curve)</h2>
        <div class="slider-row">
          <div class="field" style="min-width:260px;">
            <label>Targeting Fraction (Top-K Uplift Rank): <strong id="lbl-topk">35%</strong></label>
            <input type="range" id="rng-topk" min="5" max="100" step="5" value="35" oninput="updateRoiSim()" />
          </div>
          <div class="field">
            <label>Promo Cost per Customer ($)</label>
            <input type="number" id="inp-cost" value="1.0" min="0.1" step="0.1" oninput="updateRoiSim()" />
          </div>
          <div class="field">
            <label>Conversion Value ($)</label>
            <input type="number" id="inp-val" value="44.0" min="1" step="1" oninput="updateRoiSim()" />
          </div>
        </div>
        <div class="kpi-grid" id="roi-kpis"></div>
        <div id="chart-roi" style="height:320px;"></div>
      </div>
    </section>

    <section id="tab-ab" class="tab-panel">
      <div class="grid-2">
        <div class="card">
          <h2>Holdout Causal Customer Quadrants (n = 16,000)</h2>
          <div id="chart-quadrants" style="height:330px;"></div>
        </div>
        <div class="card">
          <h2>Live A/B Test Significance &amp; SRM (Sample Ratio Mismatch) Checker</h2>
          <div class="slider-row">
            <div class="field"><label>Control Visitors</label><input type="number" id="ab-cn" value="8000" oninput="calcAB()" /></div>
            <div class="field"><label>Control Conversions</label><input type="number" id="ab-cc" value="848" oninput="calcAB()" /></div>
            <div class="field"><label>Treatment Visitors</label><input type="number" id="ab-tn" value="8000" oninput="calcAB()" /></div>
            <div class="field"><label>Treatment Conversions</label><input type="number" id="ab-tc" value="1216" oninput="calcAB()" /></div>
          </div>
          <div id="ab-result"></div>
        </div>
      </div>
    </section>

    <section id="tab-mlops" class="tab-panel">
      <div class="kpi-grid">
        <div class="card"><div class="kpi-label">API Serving</div><div class="kpi-value">FastAPI :8001</div><div class="kpi-sub">Single + Batch Uplift &amp; SHAP</div></div>
        <div class="card"><div class="kpi-label">Experiment Tracking</div><div class="kpi-value">MLflow</div><div class="kpi-sub">S/T/X-Learner Artifact Registry</div></div>
        <div class="card"><div class="kpi-label">Drift Guardrails</div><div class="kpi-value">PSI &amp; KS-Test</div><div class="kpi-sub">Green &lt; 0.10 · Amber &lt; 0.25</div></div>
        <div class="card"><div class="kpi-label">CI/CD Pipeline</div><div class="kpi-value">GitHub Actions</div><div class="kpi-sub">Ruff + Pytest + Docker Build</div></div>
      </div>
      <div class="card">
        <h2>Interactive PSI (Population Stability Index) Drift Simulator</h2>
        <div class="slider-row">
          <div class="field" style="min-width:280px;">
            <label>Simulated Covariate Shift Intensity: <strong id="lbl-shift">15%</strong></label>
            <input type="range" id="rng-shift" min="0" max="60" step="5" value="15" oninput="updatePsiSim()" />
          </div>
        </div>
        <div id="chart-psi" style="height:310px;"></div>
        <div id="psi-banner" class="banner ok"></div>
      </div>
    </section>
  </main>

  <script>
    const EVAL_DATA = {data_json};
    const DARK_LAYOUT = {{
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: {{ color: '#e5e7eb', size: 12 }},
      margin: {{ t: 24, r: 16, b: 46, l: 56 }},
      xaxis: {{ gridcolor: 'rgba(255,255,255,0.06)' }},
      yaxis: {{ gridcolor: 'rgba(255,255,255,0.06)' }},
    }};

    function switchTab(id, btn) {{
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      btn.classList.add('active');
      window.dispatchEvent(new Event('resize'));
    }}

    function initQini() {{
      const colors = {{
        'X-Learner (XGBoost + Propensity)': '#10b981',
        'S-Learner (XGBoost)': '#38bdf8',
        'T-Learner (XGBoost)': '#f59e0b',
      }};
      const traces = [];
      let randCurve = null;
      const rows = [];
      for (const [name, info] of Object.entries(EVAL_DATA.learners)) {{
        const c = info.qini_curve;
        randCurve = c;
        traces.push({{
          x: c.map(p => (p.fraction * 100).toFixed(1)),
          y: c.map(p => p.qini_model),
          mode: 'lines',
          name: name,
          line: {{ width: name.includes('X-Learner') ? 3.5 : 2, color: colors[name] || '#a78bfa' }},
        }});
        rows.push({{
          Learner: name,
          Qini: info.qini_coefficient,
          AUUC: info.auuc,
          'Uplift@30%': info.uplift_at_30pct,
          'ROC AUC (Ctrl/Trt)': `${{info.roc_auc_control}} / ${{info.roc_auc_treatment}}`,
          'ROI@35%': `${{info.roi_simulation.roi_targeted_pct}}%`,
        }});
      }}
      if (randCurve) {{
        traces.push({{
          x: randCurve.map(p => (p.fraction * 100).toFixed(1)),
          y: randCurve.map(p => p.qini_random),
          mode: 'lines',
          name: 'Random Baseline',
          line: {{ dash: 'dash', color: '#6b7280', width: 2 }},
        }});
      }}
      Plotly.newPlot('chart-qini', traces, {{
        ...DARK_LAYOUT,
        xaxis: {{ ...DARK_LAYOUT.xaxis, title: 'Population Targeted (%)' }},
        yaxis: {{ ...DARK_LAYOUT.yaxis, title: 'Cumulative Incremental Conversions' }},
      }}, {{ responsive: true }});

      const cols = Object.keys(rows[0]);
      let html = '<table><thead><tr>' + cols.map(c => `<th>${{c}}</th>`).join('') + '</tr></thead><tbody>';
      for (const r of rows) {{
        html += '<tr>' + cols.map(c => `<td>${{r[c]}}</td>`).join('') + '</tr>';
      }}
      html += '</tbody></table>';
      document.getElementById('tbl-learners').innerHTML = html;
    }}

    function interpolateQini(curve, frac) {{
      let best = curve[0];
      let minDiff = 999;
      for (const pt of curve) {{
        const d = Math.abs(pt.fraction - frac);
        if (d < minDiff) {{ minDiff = d; best = pt; }}
      }}
      return best;
    }}

    function updateRoiSim() {{
      const pct = Number(document.getElementById('rng-topk').value);
      const cost = Number(document.getElementById('inp-cost').value || 1.0);
      const val = Number(document.getElementById('inp-val').value || 44.0);
      document.getElementById('lbl-topk').textContent = pct + '%';

      const frac = pct / 100.0;
      const xLearner = EVAL_DATA.learners['X-Learner (XGBoost + Propensity)'];
      const pt = interpolateQini(xLearner.qini_curve, frac);
      const fullPt = xLearner.qini_curve[xLearner.qini_curve.length - 1];

      const pop = 16000;
      const targeted = Math.round(pop * frac);
      const spendTargeted = targeted * cost;
      const spendAll = pop * cost;

      const grossTargeted = pt.qini_model * val;
      const netTargeted = grossTargeted - spendTargeted;
      const roiTargeted = spendTargeted > 0 ? (netTargeted / spendTargeted) * 100 : 0;

      const grossRandom = pt.qini_random * val;
      const netRandom = grossRandom - spendTargeted;
      const roiRandom = spendTargeted > 0 ? (netRandom / spendTargeted) * 100 : 0;

      const netAll = (fullPt.qini_model * val) - spendAll;
      const roiAll = spendAll > 0 ? (netAll / spendAll) * 100 : 0;

      document.getElementById('roi-kpis').innerHTML = `
        <div class="card"><div class="kpi-label">Customers Targeted</div><div class="kpi-value">${{targeted.toLocaleString()}}</div><div class="kpi-sub">Budget Saved: ${{(100 - pct)}}%</div></div>
        <div class="card"><div class="kpi-label">Targeted Net Profit</div><div class="kpi-value">$${{netTargeted.toFixed(0)}}</div><div class="kpi-sub">ROI: ${{roiTargeted.toFixed(1)}}%</div></div>
        <div class="card"><div class="kpi-label">Target-All Net Profit</div><div class="kpi-value">$${{netAll.toFixed(0)}}</div><div class="kpi-sub">ROI: ${{roiAll.toFixed(1)}}%</div></div>
        <div class="card"><div class="kpi-label">Random-${{pct}}% Net Profit</div><div class="kpi-value">$${{netRandom.toFixed(0)}}</div><div class="kpi-sub">ROI: ${{roiRandom.toFixed(1)}}%</div></div>
      `;

      Plotly.newPlot('chart-roi', [{{
        x: [`X-Learner Top-${{pct}}%`, `Random Top-${{pct}}%`, 'Target-All (100%)'],
        y: [roiTargeted, roiRandom, roiAll],
        type: 'bar',
        text: [`${{roiTargeted.toFixed(1)}}%`, `${{roiRandom.toFixed(1)}}%`, `${{roiAll.toFixed(1)}}%`],
        textposition: 'auto',
        marker: {{ color: ['#10b981', '#f59e0b', '#38bdf8'] }},
      }}], {{
        ...DARK_LAYOUT,
        yaxis: {{ ...DARK_LAYOUT.yaxis, title: 'Campaign ROI (%)' }},
      }}, {{ responsive: true }});
    }}

    function normCdf(z) {{
      const t = 1 / (1 + 0.2316419 * Math.abs(z));
      const d = 0.3989423 * Math.exp(-z * z / 2);
      let p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
      return z > 0 ? 1 - p : p;
    }}

    function calcAB() {{
      const cn = Math.max(1, Number(document.getElementById('ab-cn').value));
      const cc = Math.min(cn, Math.max(0, Number(document.getElementById('ab-cc').value)));
      const tn = Math.max(1, Number(document.getElementById('ab-tn').value));
      const tc = Math.min(tn, Math.max(0, Number(document.getElementById('ab-tc').value)));

      const p1 = cc / cn, p2 = tc / tn;
      const pooled = (cc + tc) / (cn + tn);
      const se = Math.sqrt(pooled * (1 - pooled) * (1 / cn + 1 / tn)) || 1e-9;
      const z = (p2 - p1) / se;
      const pVal = 2 * (1 - normCdf(Math.abs(z)));
      const liftPct = p1 > 0 ? ((p2 - p1) / p1) * 100 : 0;

      const total = cn + tn;
      const expHalf = total / 2;
      const srmChi2 = Math.pow(cn - expHalf, 2) / expHalf + Math.pow(tn - expHalf, 2) / expHalf;
      const srmFlag = srmChi2 > 3.841;

      document.getElementById('ab-result').innerHTML = `
        <table>
          <tr><th>Control Rate</th><td>${{(p1*100).toFixed(2)}}% (${{cc}}/${{cn}})</td></tr>
          <tr><th>Treatment Rate</th><td>${{(p2*100).toFixed(2)}}% (${{tc}}/${{tn}})</td></tr>
          <tr><th>Relative Uplift</th><td>${{liftPct >= 0 ? '+' : ''}}${{liftPct.toFixed(2)}}%</td></tr>
          <tr><th>Two-Sided p-value (Z=${{z.toFixed(2)}})</th><td>${{pVal < 0.0001 ? '< 0.0001' : pVal.toFixed(4)}}</td></tr>
          <tr><th>SRM Chi-Square (50/50 split)</th><td>${{srmChi2.toFixed(3)}} (${{srmFlag ? 'ALERT: Ratio Mismatch' : 'Healthy 50/50 Split'}})</td></tr>
        </table>
        <div class="banner ${{srmFlag ? 'warn' : (pVal < 0.05 ? 'ok' : 'warn')}}">
          ${{srmFlag ? 'Sample Ratio Mismatch detected! Investigate randomization logging before shipping.' : (pVal < 0.05 && p2 > p1 ? 'Statistically Significant Winner (p < 0.05) with clean SRM split — Safe to ship.' : 'No significant positive uplift detected at alpha = 0.05.')}}
        </div>
      `;
    }}

    function initQuadrants() {{
      const q = EVAL_DATA.quadrant_distribution_test;
      Plotly.newPlot('chart-quadrants', [{{
        x: Object.keys(q),
        y: Object.values(q),
        type: 'bar',
        text: Object.values(q),
        textposition: 'auto',
        marker: {{ color: ['#10b981', '#38bdf8', '#f43f5e', '#9ca3af'] }},
      }}], {{
        ...DARK_LAYOUT,
        yaxis: {{ ...DARK_LAYOUT.yaxis, title: 'Holdout Customers' }},
      }}, {{ responsive: true }});
    }}

    function updatePsiSim() {{
      const shift = Number(document.getElementById('rng-shift').value);
      document.getElementById('lbl-shift').textContent = shift + '%';
      const basePsi = {{
        recency: 0.012,
        history_spend: 0.018,
        mens: 0.009,
        womens: 0.014,
        newbie: 0.006,
      }};
      const features = Object.keys(basePsi);
      const vals = features.map((f, idx) => Number((basePsi[f] + (shift / 100) * (0.42 - idx * 0.05)).toFixed(3)));
      const maxPsi = Math.max(...vals);

      Plotly.newPlot('chart-psi', [{{
        x: features,
        y: vals,
        type: 'bar',
        text: vals,
        textposition: 'auto',
        marker: {{ color: vals.map(v => v >= 0.25 ? '#f43f5e' : (v >= 0.10 ? '#f59e0b' : '#10b981')) }},
      }}], {{
        ...DARK_LAYOUT,
        yaxis: {{ ...DARK_LAYOUT.yaxis, range: [0, 0.4], title: 'PSI Score' }},
      }}, {{ responsive: true }});

      const banner = document.getElementById('psi-banner');
      if (maxPsi >= 0.25) {{
        banner.className = 'banner warn';
        banner.textContent = `CRITICAL DRIFT (Max PSI = ${{maxPsi}} >= 0.25): Trigger X-Learner retraining workflow via MLflow & GitHub Actions.`;
      }} else if (maxPsi >= 0.10) {{
        banner.className = 'banner warn';
        banner.textContent = `MODERATE DRIFT (Max PSI = ${{maxPsi}} in [0.10, 0.25)): Monitor calibration closely.`;
      }} else {{
        banner.className = 'banner ok';
        banner.textContent = `HEALTHY DISTRIBUTION (Max PSI = ${{maxPsi}} < 0.10): Champion X-Learner remains well-calibrated.`;
      }}
    }}

    initQini();
    updateRoiSim();
    initQuadrants();
    calcAB();
    updatePsiSim();
  </script>
</body>
</html>
"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    out = DOCS_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build_pages()
    print(f"Built RetentionIQ Pages demo: {p} ({p.stat().st_size:,} bytes)")
