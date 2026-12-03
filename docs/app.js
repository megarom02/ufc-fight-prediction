// Client-side matchup predictor using exported Logistic Regression weights.

(() => {
  "use strict";

  const state = {
    model: null,
    statKeys: [],
    fighters: [],
    byName: new Map(),
    selectedA: null,
    selectedB: null,
  };

  // DOM references
  const rosterCountEl = document.getElementById("roster-count");
  const formEl = document.getElementById("matchup-form");
  const predictBtn = document.getElementById("predict-btn");
  const swapBtn = document.getElementById("swap-btn");
  const titleToggle = document.getElementById("title-bout-toggle");
  const errorEl = document.getElementById("form-error");
  const resultSection = document.getElementById("result-section");

  const winnerNameEl = document.getElementById("winner-name");
  const confidenceBadgeEl = document.getElementById("confidence-badge");
  const divisionBadgeEl = document.getElementById("division-badge");
  const barNameA = document.getElementById("bar-name-a");
  const barNameB = document.getElementById("bar-name-b");
  const barPctA = document.getElementById("bar-pct-a");
  const barPctB = document.getElementById("bar-pct-b");
  const probFillA = document.getElementById("prob-fill-a");
  const probFillB = document.getElementById("prob-fill-b");
  const factorsListEl = document.getElementById("factors-list");
  const tapeThA = document.getElementById("tape-th-a");
  const tapeThB = document.getElementById("tape-th-b");
  const tapeBodyEl = document.getElementById("tape-body");
  const footerNoteEl = document.getElementById("model-footer-note");

  // Model inference (matches src/ufc_predictor/inference.py)

  function safeDiv(num, den) {
    return den > 0 ? num / den : 0.0;
  }

  function assignEra(year) {
    if (year <= 2000) return "early_ufc";
    if (year <= 2013) return "zuffa_expansion";
    if (year <= 2020) return "modern_espn";
    return "contemporary";
  }

  function expandStats(fighter) {
    const obj = {};
    for (let i = 0; i < state.statKeys.length; i++) {
      obj[state.statKeys[i]] = fighter.s[i];
    }
    return obj;
  }

  function computeSideRates(s, bayesPrior) {
    const tf = Math.max(s.Total_Fights || 0, 0);
    const exp = Math.max(s.Experience_Years || 0, 0.5);
    const layoff = Math.max(s.Days_Since_Last_Fight || 0, 0);
    return {
      Win_Rate: safeDiv(s.Wins || 0, tf),
      Bayes_Win_Rate: ((s.Wins || 0) + 0.5 * bayesPrior) / (tf + bayesPrior),
      Loss_Rate: safeDiv(s.Losses || 0, tf),
      Sig_Str_Acc: safeDiv(s.Sig_Str_Landed || 0, s.Sig_Str_Attempted || 0),
      Total_Str_Acc: safeDiv(s.Totals_Str_Landed || 0, s.Totals_Str_Attempted || 0),
      Head_Str_Share: safeDiv(s.Sig_Str_Landed_Head || 0, s.Sig_Str_Landed || 0),
      Ground_Str_Share: safeDiv(s.Sig_Str_Landed_Ground || 0, s.Sig_Str_Landed || 0),
      Net_Streak: (s.Win_Streak || 0) - (s.Lose_Streak || 0),
      Activity_Rate: (s.Total_Fights || 0) / exp,
      Log_Total_Fights: Math.log1p(tf),
      Log_Layoff_Days: Math.log1p(layoff),
    };
  }

  function computeFeatureDict(sa, sb, weightClass, titleBout, bayesPrior) {
    const feat = {
      Title_Bout: titleBout ? 1.0 : 0.0,
      Is_USA: 1.0,
      Weight_Class: weightClass,
      Continent: "North America",
      Era: assignEra(2026),
    };

    for (const key of state.statKeys) {
      if (key === "Name" || key === "Draws") continue;
      feat[`Diff_${key}`] = (sa[key] || 0) - (sb[key] || 0);
    }

    const ra = computeSideRates(sa, bayesPrior);
    const rb = computeSideRates(sb, bayesPrior);
    for (const key of Object.keys(ra)) {
      feat[`Diff_${key}`] = ra[key] - rb[key];
    }

    const da = (sa.Is_Debut || 0) === 1;
    const db = (sb.Is_Debut || 0) === 1;
    feat.Any_Debut = da || db ? 1.0 : 0.0;
    feat.Both_Debut = da && db ? 1.0 : 0.0;
    return feat;
  }

  function transformFeatures(model, feats) {
    const vec = [];
    for (let i = 0; i < model.num_cols.length; i++) {
      const col = model.num_cols[i];
      let val = feats[col];
      if (val === undefined || val === null || Number.isNaN(val)) {
        val = model.num_medians[i];
      }
      const scale = model.num_scales[i];
      vec.push(scale !== 0 ? (val - model.num_means[i]) / scale : 0.0);
    }

    for (let i = 0; i < model.cat_cols.length; i++) {
      const col = model.cat_cols[i];
      let cval = feats[col];
      if (!cval) cval = model.cat_most_frequent[i];
      const cstr = String(cval);
      const cats = model.cat_categories[i];
      for (let j = 0; j < cats.length; j++) {
        vec.push(cstr === cats[j] ? 1.0 : 0.0);
      }
    }
    return vec;
  }

  function sigmoid(z) {
    return 1.0 / (1.0 + Math.exp(-z));
  }

  function predictMatchup(fighterA, fighterB, titleBout) {
    const model = state.model;
    const sa = expandStats(fighterA);
    const sb = expandStats(fighterB);
    const weightClass = fighterA.w || fighterB.w || "Lightweight";
    const prior = model.bayes_win_rate_prior;

    const featsFwd = computeFeatureDict(sa, sb, weightClass, titleBout, prior);
    const featsRev = computeFeatureDict(sb, sa, weightClass, titleBout, prior);

    const zVecFwd = transformFeatures(model, featsFwd);
    const zVecRev = transformFeatures(model, featsRev);

    let logitFwd = model.intercept;
    let logitRev = model.intercept;
    for (let i = 0; i < model.coef.length; i++) {
      logitFwd += model.coef[i] * zVecFwd[i];
      logitRev += model.coef[i] * zVecRev[i];
    }

    const pFwd = sigmoid(logitFwd);
    const pRev = sigmoid(logitRev);
    const probA = 0.5 * (pFwd + (1.0 - pRev));
    const probB = 1.0 - probA;

    // Per-feature contribution for numeric Diff_* features
    const factors = [];
    for (let i = 0; i < model.num_cols.length; i++) {
      const col = model.num_cols[i];
      if (!col.startsWith("Diff_")) continue;
      const contrib = 0.5 * model.coef[i] * (zVecFwd[i] - zVecRev[i]);
      if (Math.abs(contrib) < 1e-6) continue;
      factors.push({
        feature: col,
        label: (model.feature_labels && model.feature_labels[col]) || col.replace(/^Diff_/, "").replaceAll("_", " "),
        contribution: contrib,
      });
    }
    factors.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

    const maxP = Math.max(probA, probB);
    let confidence = "Strong Favorite";
    if (maxP < 0.54) confidence = "Toss-Up";
    else if (maxP < 0.61) confidence = "Slight Edge";
    else if (maxP < 0.70) confidence = "Clear Favorite";

    return {
      fighterA,
      fighterB,
      statsA: sa,
      statsB: sb,
      weightClass,
      titleBout,
      probA,
      probB,
      winner: probA >= 0.5 ? fighterA : fighterB,
      confidence,
      topFactors: factors.slice(0, 5),
    };
  }

  // Fighter search autocomplete

  function formatRecord(fighter) {
    const s = expandStats(fighter);
    return `${Math.round(s.Wins || 0)}-${Math.round(s.Losses || 0)} UFC`;
  }

  function formatMeta(fighter) {
    const s = expandStats(fighter);
    const elo = Math.round(s.Elo || 1500);
    return `${fighter.w} | ${Math.round(s.Wins || 0)}-${Math.round(s.Losses || 0)} UFC | Elo ${elo}`;
  }

  function setupCombo(side) {
    const input = document.getElementById(`fighter-${side}-input`);
    const list = document.getElementById(`fighter-${side}-list`);
    const meta = document.getElementById(`fighter-${side}-meta`);
    const clearBtn = document.querySelector(`.clear-btn[data-clear="${side}"]`);

    let activeIdx = -1;
    let currentMatches = [];

    function setFighter(fighter) {
      if (side === "a") state.selectedA = fighter;
      else state.selectedB = fighter;

      if (fighter) {
        input.value = fighter.n;
        meta.textContent = formatMeta(fighter);
        clearBtn.hidden = false;
      } else {
        input.value = "";
        meta.textContent = "Select a fighter to load career stats";
        clearBtn.hidden = true;
      }
      closeList();
      updateButtonState();
    }

    function closeList() {
      list.hidden = true;
      input.setAttribute("aria-expanded", "false");
      activeIdx = -1;
    }

    function renderMatches(query) {
      const q = query.trim().toLowerCase();
      if (!q) {
        currentMatches = state.fighters.slice(0, 25);
      } else {
        const starts = [];
        const contains = [];
        for (let i = 0; i < state.fighters.length; i++) {
          const f = state.fighters[i];
          const lower = f.n.toLowerCase();
          if (lower.startsWith(q)) starts.push(f);
          else if (lower.includes(q)) contains.push(f);
          if (starts.length + contains.length >= 40) break;
        }
        currentMatches = starts.concat(contains).slice(0, 30);
      }

      list.innerHTML = "";
      if (currentMatches.length === 0) {
        const li = document.createElement("li");
        li.className = "dropdown-empty";
        li.textContent = "No matching UFC fighter found";
        list.appendChild(li);
      } else {
        currentMatches.forEach((f, idx) => {
          const li = document.createElement("li");
          li.className = "dropdown-item";
          li.setAttribute("role", "option");
          li.dataset.index = String(idx);

          const nameSpan = document.createElement("span");
          nameSpan.className = "dropdown-name";
          nameSpan.textContent = f.n;

          const subSpan = document.createElement("span");
          subSpan.className = "dropdown-sub";
          subSpan.textContent = `${f.w} | ${formatRecord(f)}`;

          li.appendChild(nameSpan);
          li.appendChild(subSpan);

          li.addEventListener("mousedown", (ev) => {
            ev.preventDefault();
            setFighter(f);
            if (state.selectedA && state.selectedB && state.selectedA.n !== state.selectedB.n) {
              runPrediction();
            }
          });
          list.appendChild(li);
        });
      }

      activeIdx = currentMatches.length > 0 ? 0 : -1;
      highlightActive();
      list.hidden = false;
      input.setAttribute("aria-expanded", "true");
    }

    function highlightActive() {
      const items = list.querySelectorAll(".dropdown-item");
      items.forEach((el, idx) => {
        el.classList.toggle("active", idx === activeIdx);
      });
      if (activeIdx >= 0 && items[activeIdx]) {
        items[activeIdx].scrollIntoView({ block: "nearest" });
      }
    }

    input.addEventListener("focus", () => {
      if (state.fighters.length) renderMatches(input.value);
    });

    input.addEventListener("input", () => {
      const exact = state.byName.get(input.value.trim().toLowerCase()) || null;
      if (side === "a") state.selectedA = exact;
      else state.selectedB = exact;
      clearBtn.hidden = input.value.length === 0;
      meta.textContent = exact ? formatMeta(exact) : "Choose a fighter from the list";
      updateButtonState();
      renderMatches(input.value);
    });

    input.addEventListener("keydown", (ev) => {
      if (list.hidden) return;
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        if (currentMatches.length) {
          activeIdx = (activeIdx + 1) % currentMatches.length;
          highlightActive();
        }
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        if (currentMatches.length) {
          activeIdx = (activeIdx - 1 + currentMatches.length) % currentMatches.length;
          highlightActive();
        }
      } else if (ev.key === "Enter") {
        if (activeIdx >= 0 && currentMatches[activeIdx]) {
          ev.preventDefault();
          setFighter(currentMatches[activeIdx]);
          if (state.selectedA && state.selectedB && state.selectedA.n !== state.selectedB.n) {
            runPrediction();
          }
        }
      } else if (ev.key === "Escape") {
        closeList();
      }
    });

    input.addEventListener("blur", () => {
      setTimeout(closeList, 120);
    });

    clearBtn.addEventListener("click", () => {
      setFighter(null);
      input.focus();
    });

    return { setFighter };
  }

  const comboA = setupCombo("a");
  const comboB = setupCombo("b");

  function updateButtonState() {
    const ready = Boolean(state.model && state.selectedA && state.selectedB);
    predictBtn.disabled = !ready;
    if (ready && state.selectedA.n === state.selectedB.n) {
      errorEl.textContent = "Please choose two different fighters.";
      errorEl.hidden = false;
      predictBtn.disabled = true;
    } else {
      errorEl.hidden = true;
    }
  }

  // Render prediction output

  function renderPrediction(res) {
    resultSection.hidden = false;

    winnerNameEl.textContent = res.winner.n;
    confidenceBadgeEl.textContent = `${res.confidence} (${(Math.max(res.probA, res.probB) * 100).toFixed(1)}%)`;
    divisionBadgeEl.textContent = res.titleBout ? `${res.weightClass} - Title Bout` : res.weightClass;

    const pctA = (res.probA * 100).toFixed(1);
    const pctB = (res.probB * 100).toFixed(1);
    barNameA.textContent = res.fighterA.n;
    barNameB.textContent = res.fighterB.n;
    barPctA.textContent = `${pctA}%`;
    barPctB.textContent = `${pctB}%`;
    probFillA.style.width = `${pctA}%`;
    probFillB.style.width = `${pctB}%`;

    // Key ML factors
    factorsListEl.innerHTML = "";
    const maxAbs = res.topFactors.length
      ? Math.max(...res.topFactors.map((f) => Math.abs(f.contribution)), 0.05)
      : 1;

    res.topFactors.forEach((f) => {
      const favorsA = f.contribution > 0;
      const favName = favorsA ? res.fighterA.n : res.fighterB.n;
      const widthPct = Math.max(8, Math.round((Math.abs(f.contribution) / maxAbs) * 100));

      const row = document.createElement("div");
      row.className = "factor-row";

      const top = document.createElement("div");
      top.className = "factor-top";

      const label = document.createElement("span");
      label.className = "factor-label";
      label.textContent = f.label;

      const fav = document.createElement("span");
      fav.className = `factor-fav ${favorsA ? "fav-red" : "fav-blue"}`;
      fav.textContent = `Edge: ${favName.split(" ").slice(-1)[0]} (+${Math.abs(f.contribution).toFixed(3)})`;

      top.appendChild(label);
      top.appendChild(fav);

      const barBg = document.createElement("div");
      barBg.className = "factor-bar-bg";

      const barFill = document.createElement("div");
      barFill.className = `factor-bar-fill ${favorsA ? "factor-bar-red" : "factor-bar-blue"}`;
      barFill.style.width = `${widthPct}%`;

      barBg.appendChild(barFill);
      row.appendChild(top);
      row.appendChild(barBg);
      factorsListEl.appendChild(row);
    });

    // Tale of the tape
    tapeThA.textContent = res.fighterA.n.split(" ").slice(-1)[0];
    tapeThB.textContent = res.fighterB.n.split(" ").slice(-1)[0];

    const sa = res.statsA;
    const sb = res.statsB;
    const accA = safeDiv(sa.Sig_Str_Landed || 0, sa.Sig_Str_Attempted || 0) * 100;
    const accB = safeDiv(sb.Sig_Str_Landed || 0, sb.Sig_Str_Attempted || 0) * 100;

    const rows = [
      {
        label: "UFC Record",
        aText: `${Math.round(sa.Wins || 0)}-${Math.round(sa.Losses || 0)}`,
        bText: `${Math.round(sb.Wins || 0)}-${Math.round(sb.Losses || 0)}`,
        aNum: safeDiv(sa.Wins || 0, sa.Total_Fights || 0),
        bNum: safeDiv(sb.Wins || 0, sb.Total_Fights || 0),
      },
      {
        label: "Dynamic Elo",
        aText: Math.round(sa.Elo || 1500).toString(),
        bText: Math.round(sb.Elo || 1500).toString(),
        aNum: sa.Elo || 1500,
        bNum: sb.Elo || 1500,
      },
      {
        label: "Opp. Avg Elo (SOS)",
        aText: Math.round(sa.SOS_Elo || 1500).toString(),
        bText: Math.round(sb.SOS_Elo || 1500).toString(),
        aNum: sa.SOS_Elo || 1500,
        bNum: sb.SOS_Elo || 1500,
      },
      {
        label: "Sig. Strikes / Fight",
        aText: (sa.Sig_Str_Landed || 0).toFixed(1),
        bText: (sb.Sig_Str_Landed || 0).toFixed(1),
        aNum: sa.Sig_Str_Landed || 0,
        bNum: sb.Sig_Str_Landed || 0,
      },
      {
        label: "Strike Accuracy",
        aText: `${accA.toFixed(1)}%`,
        bText: `${accB.toFixed(1)}%`,
        aNum: accA,
        bNum: accB,
      },
      {
        label: "Takedown Accuracy",
        aText: `${((sa.Totals_Td_Pct || 0) * 100).toFixed(0)}%`,
        bText: `${((sb.Totals_Td_Pct || 0) * 100).toFixed(0)}%`,
        aNum: sa.Totals_Td_Pct || 0,
        bNum: sb.Totals_Td_Pct || 0,
      },
      {
        label: "Control Time / Fight",
        aText: `${Math.round(sa.Totals_Ctrl_Sec || 0)}s`,
        bText: `${Math.round(sb.Totals_Ctrl_Sec || 0)}s`,
        aNum: sa.Totals_Ctrl_Sec || 0,
        bNum: sb.Totals_Ctrl_Sec || 0,
      },
      {
        label: "Last Bout in Dataset",
        aText: res.fighterA.d,
        bText: res.fighterB.d,
        aNum: null,
        bNum: null,
      },
    ];

    tapeBodyEl.innerHTML = "";
    rows.forEach((r) => {
      const tr = document.createElement("tr");
      const tdA = document.createElement("td");
      const tdM = document.createElement("td");
      const tdB = document.createElement("td");

      const aWins = r.aNum !== null && r.aNum > r.bNum;
      const bWins = r.bNum !== null && r.bNum > r.aNum;

      tdA.className = `tape-val-a ${aWins ? "tape-better" : bWins ? "tape-muted" : ""}`;
      tdM.className = "tape-metric";
      tdB.className = `tape-val-b ${bWins ? "tape-better" : aWins ? "tape-muted" : ""}`;

      tdA.textContent = r.aText;
      tdM.textContent = r.label;
      tdB.textContent = r.bText;

      tr.appendChild(tdA);
      tr.appendChild(tdM);
      tr.appendChild(tdB);
      tapeBodyEl.appendChild(tr);
    });
  }

  function runPrediction() {
    if (!state.model || !state.selectedA || !state.selectedB) return;
    if (state.selectedA.n === state.selectedB.n) {
      updateButtonState();
      return;
    }
    const res = predictMatchup(state.selectedA, state.selectedB, titleToggle.checked);
    renderPrediction(res);
  }

  // Event listeners

  formEl.addEventListener("submit", (ev) => {
    ev.preventDefault();
    runPrediction();
  });

  swapBtn.addEventListener("click", () => {
    const prevA = state.selectedA;
    const prevB = state.selectedB;
    comboA.setFighter(prevB);
    comboB.setFighter(prevA);
    if (state.selectedA && state.selectedB && state.selectedA.n !== state.selectedB.n) {
      runPrediction();
    }
  });

  titleToggle.addEventListener("change", () => {
    if (!resultSection.hidden && state.selectedA && state.selectedB) {
      runPrediction();
    }
  });

  document.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const fA = state.byName.get(btn.dataset.a.toLowerCase());
      const fB = state.byName.get(btn.dataset.b.toLowerCase());
      if (fA && fB) {
        comboA.setFighter(fA);
        comboB.setFighter(fB);
        runPrediction();
      }
    });
  });

  // Load model and fighter data

  async function init() {
    try {
      const [modelRes, fightersRes] = await Promise.all([
        fetch("data/model.json"),
        fetch("data/fighters.json"),
      ]);
      if (!modelRes.ok || !fightersRes.ok) {
        throw new Error("Failed to load ML model artifacts.");
      }

      const [modelData, fightersData] = await Promise.all([
        modelRes.json(),
        fightersRes.json(),
      ]);

      state.model = modelData;
      state.statKeys = fightersData.stat_keys;
      state.fighters = fightersData.fighters;
      state.byName = new Map(fightersData.fighters.map((f) => [f.n.toLowerCase(), f]));

      rosterCountEl.textContent = fightersData.count.toLocaleString();

      if (modelData.metadata && modelData.metadata.cv_roc_auc) {
        const m = modelData.metadata;
        footerNoteEl.textContent =
          `${m.model_name} trained on ${m.total_bouts.toLocaleString()} UFC fights (${m.roster_date_range}) | ` +
          `5-fold CV ROC-AUC: ${m.cv_roc_auc.toFixed(4)} (Fold 5: ${m.fold5_roc_auc.toFixed(4)})`;
      }

      // Default matchup on page load
      const defaultA = state.byName.get("islam makhachev") || state.fighters[0];
      const defaultB = state.byName.get("ilia topuria") || state.fighters[1];
      if (defaultA && defaultB) {
        comboA.setFighter(defaultA);
        comboB.setFighter(defaultB);
        runPrediction();
      }
    } catch (err) {
      errorEl.textContent = `Could not load ML model data: ${err.message}`;
      errorEl.hidden = false;
    }
  }

  init();
})();
