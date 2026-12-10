(() => {
  'use strict';

  const D = window.POMDP_DATA;
  if (!D) return;

  // ---------- Utility ----------
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  // ---------- 1. Hero KPI Strip ----------
  const kpiWrap = $('#kpi-strip');
  kpiWrap.innerHTML = D.meta.stats.map(s => `
    <div class="kpi-card">
      <div class="kpi-val">${esc(s.value)}</div>
      <div class="kpi-label">${esc(s.label)}</div>
      <div class="kpi-sub">${esc(s.sub)}</div>
    </div>
  `).join('');

  // ---------- 2. Hero Synchronized Video + Progress Curve ----------
  function initHeroSyncDemo() {
    const data = window.forestComparisonData;
    const video = $('#hero-sync-video');
    const videoStage = $('#hero-video-stage');
    const svgEl = $('#hero-sync-chart');
    if (!data?.rows?.length || !video || !svgEl) return;

    const playBtn = $('#hero-play-btn');
    const slider = $('#hero-seek-slider');
    const clock = $('#hero-sync-clock');
    const valGt = $('#readout-gt');
    const valForest = $('#readout-forest');
    const valRobo = $('#readout-robometer');
    const statusEl = $('#hero-sync-status');

    const W = 720, H = 250;
    const L = 74, R = 702, T = 16, B = 198;
    const dur = data.duration_seconds;
    const x = t => L + (R - L) * (t / dur);
    const y = p => B - (B - T) * (p / 100);
    const clamp = t => Math.max(0, Math.min(Number.isFinite(t) ? t : 0, dur));

    const ns = 'http://www.w3.org/2000/svg';
    const makeSvg = (tag, attrs, text) => {
      const n = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
      if (text !== undefined) n.textContent = text;
      return n;
    };

    const grid = $('#sync-grid');
    [0, 25, 50, 75, 100].forEach(p => {
      grid.appendChild(makeSvg('line', { x1: L, x2: R, y1: y(p), y2: y(p), stroke: p === 0 ? '#cdd6d0' : '#e3e8e5', 'stroke-width': 1 }));
      grid.appendChild(makeSvg('text', { x: L - 10, y: y(p) + 4, 'text-anchor': 'end', fill: '#6e7d7b', 'font-size': 11, 'font-weight': 600 }, `${p}%`));
    });
    // Left Y-axis spine + explicit axis title
    grid.appendChild(makeSvg('line', { x1: L, x2: L, y1: T, y2: B, stroke: '#cdd6d0', 'stroke-width': 1 }));
    const yMid = (T + B) / 2;
    grid.appendChild(makeSvg('text', {
      x: 18,
      y: yMid,
      'text-anchor': 'middle',
      fill: '#4a5957',
      'font-size': 11.5,
      'font-weight': 650,
      transform: `rotate(-90 18 ${yMid})`
    }, 'Predicted Progress (%)'));

    [0, 4, 8, 12, 16].forEach(t => {
      grid.appendChild(makeSvg('text', { x: x(t), y: B + 18, 'text-anchor': t === 16 ? 'end' : 'middle', fill: '#6e7d7b', 'font-size': 11, 'font-weight': 600 }, `${t}s`));
    });
    // X-axis title
    grid.appendChild(makeSvg('text', {
      x: (L + R) / 2,
      y: B + 39,
      'text-anchor': 'middle',
      fill: '#4a5957',
      'font-size': 11.5,
      'font-weight': 650
    }, 'Execution Time (s)'));

    const buildPath = key => data.rows.map((r, i) => `${i ? 'L' : 'M'}${x(r.time_seconds).toFixed(2)},${y(r[key]).toFixed(2)}`).join(' ');
    const fullGt = buildPath('ground_truth_percent');
    const fullForest = buildPath('forest_percent');
    const fullRobo = buildPath('robometer_percent');

    $('#sync-ghost-gt').setAttribute('d', fullGt);
    $('#sync-ghost-forest').setAttribute('d', fullForest);
    $('#sync-ghost-robo').setAttribute('d', fullRobo);

    const activeGt = $('#sync-active-gt');
    const activeForest = $('#sync-active-forest');
    const activeRobo = $('#sync-active-robo');
    activeGt.setAttribute('d', fullGt);
    activeForest.setAttribute('d', fullForest);
    activeRobo.setAttribute('d', fullRobo);

    const clipRect = $('#sync-clip-rect');
    const cursor = $('#sync-cursor');
    const dotGt = $('#sync-dot-gt');
    const dotForest = $('#sync-dot-forest');
    const dotRobo = $('#sync-dot-robo');

    slider.max = dur;
    slider.step = 1 / 30;
    video.muted = true;
    video.playsInline = true;

    function rowAt(t) {
      let lo = 0, hi = data.rows.length - 1;
      while (lo < hi) {
        const mid = Math.ceil((lo + hi) / 2);
        if (data.rows[mid].time_seconds <= t + 1e-6) lo = mid;
        else hi = mid - 1;
      }
      return data.rows[lo];
    }

    let blobLoaded = false;
    async function ensurePlayableVideo() {
      if (video.readyState >= 2) return;
      if (blobLoaded) return;
      const srcEl = video.querySelector('source');
      const srcUrl = srcEl ? srcEl.getAttribute('src') : video.currentSrc;
      if (!srcUrl) return;
      try {
        const resp = await fetch(srcUrl);
        if (!resp.ok) return;
        const blob = await resp.blob();
        const objUrl = URL.createObjectURL(blob);
        blobLoaded = true;
        if (srcEl) srcEl.remove();
        video.src = objUrl;
        video.load();
        await new Promise((resolve, reject) => {
          const onReady = () => { cleanup(); resolve(); };
          const onErr = () => { cleanup(); reject(new Error('media-load-failed')); };
          const cleanup = () => {
            video.removeEventListener('loadeddata', onReady);
            video.removeEventListener('canplay', onReady);
            video.removeEventListener('error', onErr);
          };
          video.addEventListener('loadeddata', onReady, { once: true });
          video.addEventListener('canplay', onReady, { once: true });
          video.addEventListener('error', onErr, { once: true });
          setTimeout(onReady, 2000);
        });
      } catch {
        // Fall through to native element playback
      }
    }

    function render(tRaw) {
      const t = clamp(tRaw);
      const r = rowAt(t);
      const px = x(t);
      // Reveal solid active curves strictly up to current video playhead;
      // ghost curves at 26% opacity show the full trajectory silhouette behind it.
      clipRect.setAttribute('width', Math.max(0, px - L));
      cursor.setAttribute('x1', px);
      cursor.setAttribute('x2', px);
      dotGt.setAttribute('cx', x(r.time_seconds));
      dotGt.setAttribute('cy', y(r.ground_truth_percent));
      dotForest.setAttribute('cx', x(r.time_seconds));
      dotForest.setAttribute('cy', y(r.forest_percent));
      dotRobo.setAttribute('cx', x(r.time_seconds));
      dotRobo.setAttribute('cy', y(r.robometer_percent));

      slider.value = t;
      clock.textContent = `${t.toFixed(1)} / ${dur.toFixed(1)}s`;
      valGt.textContent = `${r.ground_truth_percent.toFixed(1)}%`;
      valForest.textContent = `${r.forest_percent.toFixed(1)}%`;
      valRobo.textContent = `${r.robometer_percent.toFixed(1)}%`;
    }

    let frameHandle = null;
    let frameKind = null;
    function stopLoop() {
      if (frameHandle !== null) {
        if (frameKind === 'vfc' && typeof video.cancelVideoFrameCallback === 'function') {
          video.cancelVideoFrameCallback(frameHandle);
        } else {
          cancelAnimationFrame(frameHandle);
        }
        frameHandle = null;
        frameKind = null;
      }
    }

    function startLoop() {
      stopLoop();
      if (video.paused || video.ended) return;
      if (typeof video.requestVideoFrameCallback === 'function') {
        frameKind = 'vfc';
        frameHandle = video.requestVideoFrameCallback((_, meta) => {
          frameHandle = null;
          render(meta.mediaTime);
          startLoop();
        });
      } else {
        frameKind = 'raf';
        frameHandle = requestAnimationFrame(() => {
          frameHandle = null;
          render(video.currentTime);
          startLoop();
        });
      }
    }

    function updateBtn() {
      const playing = !video.paused && !video.ended;
      playBtn.textContent = video.ended ? 'Replay' : playing ? 'Pause' : 'Play';
      if (videoStage) videoStage.classList.toggle('is-playing', playing);
    }

    async function togglePlay() {
      if (video.ended || video.currentTime >= dur - 0.05) {
        video.currentTime = 0;
        render(0);
      }
      if (video.paused) {
        try {
          await ensurePlayableVideo();
          await video.play();
          updateBtn();
          startLoop();
        } catch (err) {
          // Retry once via Blob URL in case proxy/WKWebView rejected Range request
          if (!blobLoaded) {
            try {
              await ensurePlayableVideo();
              await video.play();
              updateBtn();
              startLoop();
              return;
            } catch { /* fall through */ }
          }
          updateBtn();
          if (statusEl) {
            statusEl.textContent = `Playback could not start (${err?.name || 'error'}). Try scrubbing the slider or clicking again.`;
          }
        }
      } else {
        video.pause();
      }
    }

    playBtn.addEventListener('click', togglePlay);
    if (videoStage) {
      videoStage.addEventListener('click', togglePlay);
    }

    slider.addEventListener('input', () => {
      const t = clamp(Number(slider.value));
      video.currentTime = t;
      render(t);
    });

    svgEl.addEventListener('click', e => {
      const rect = svgEl.getBoundingClientRect();
      const sx = ((e.clientX - rect.left) / rect.width) * W;
      const t = clamp(((sx - L) / (R - L)) * dur);
      video.currentTime = t;
      render(t);
    });

    video.addEventListener('play', () => { updateBtn(); render(video.currentTime); startLoop(); });
    video.addEventListener('playing', () => { updateBtn(); startLoop(); });
    video.addEventListener('pause', () => { updateBtn(); stopLoop(); render(video.currentTime); });
    video.addEventListener('ended', () => { updateBtn(); stopLoop(); render(dur); });
    video.addEventListener('seeked', () => render(video.currentTime));
    video.addEventListener('timeupdate', () => render(video.currentTime));

    // Start at t = 0 with faint full-trajectory preview; pre-buffer Blob seamlessly if native load fails
    video.addEventListener('error', () => { ensurePlayableVideo(); }, { once: true });
    render(0);
  }

  // ---------- 3. Four-Suite Interactive Explorer ----------
  let activeSuite = 'count';
  function renderSuites() {
    const tabsEl = $('#suite-tabs');
    tabsEl.innerHTML = D.suites.map(s => {
      const isActive = s.id === activeSuite;
      const style = isActive ? `border-color:${s.color}; background:${s.softBg};` : '';
      return `
        <button class="suite-tab ${isActive ? 'active' : ''}" data-suite="${s.id}" style="${style}">
          <div class="st-top">
            <span class="st-name" style="color:${s.color}">${esc(s.name)}</span>
            <span class="st-count" style="background:${isActive ? '#fff' : s.softBg}; color:${s.color}">${s.tasks} tasks · ${s.episodes} eps</span>
          </div>
          <div class="st-sub">${esc(s.tagline)}</div>
        </button>
      `;
    }).join('');

    $$('.suite-tab', tabsEl).forEach(btn => {
      btn.addEventListener('click', () => {
        activeSuite = btn.dataset.suite;
        renderSuites();
      });
    });

    const s = D.suites.find(x => x.id === activeSuite);
    const panel = $('#suite-panel');

    const mediaHtml = `
      <div class="video-stage">
        <video controls muted loop playsinline preload="metadata" poster="${esc(s.example.poster)}">
          <source src="${esc(s.example.video)}" type="video/mp4">
        </video>
        <span class="video-overlay-tag">${esc(s.example.code)} · ${esc(s.name)} Suite</span>
      </div>
      <div class="stage-strip" aria-label="Task stages">
        ${s.example.stages.map((st, idx) => `<span class="stage-chip"><span class="stage-idx">${idx + 1}</span>${esc(st)}</span>`).join('')}
      </div>
    `;

    panel.innerHTML = `
      <div class="suite-panel-grid">
        <div class="suite-copy">
          <h3 class="suite-title">${esc(s.tagline)}</h3>
          <p class="suite-summary">${esc(s.summary)}</p>
          <div class="suite-example-box" style="border-left-color:${s.color}">
            <div class="suite-example-head">
              <span class="suite-example-code" style="background:${s.softBg}; color:${s.color}">${esc(s.example.code)}</span>
              <span class="suite-example-title">${esc(s.example.title)}</span>
            </div>
            <p class="suite-example-desc">${esc(s.example.caption)}</p>
          </div>
          <div class="suite-actions">
            <button class="btn" id="jump-inventory-btn" style="font-size:13px; padding:7px 14px">
              Browse all ${s.tasks} ${esc(s.name)} tasks ↓
            </button>
          </div>
        </div>
        <div class="suite-media">
          ${mediaHtml}
        </div>
      </div>
    `;

    const jumpBtn = $('#jump-inventory-btn', panel);
    if (jumpBtn) {
      jumpBtn.addEventListener('click', () => {
        const invDetails = $('#inventory-details');
        invDetails.open = true;
        inventorySuite = s.id;
        renderInventory();
        invDetails.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    }
    bindZoomables(panel);
  }

  // ---------- 4. Searchable 53-Task Inventory ----------
  let inventorySuite = 'all';
  let inventoryQuery = '';
  const suiteColors = { count: '#b8861a', state: '#3e6b61', order: '#46618c', deviation: '#994b57' };
  const suiteLabels = { count: 'Count', state: 'State', order: 'Order', deviation: 'Deviation' };

  function renderInventory() {
    $$('#inventory-filters .pill-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.filter === inventorySuite);
    });
    const q = inventoryQuery.trim().toLowerCase();
    const filtered = D.tasks.filter(t => {
      if (inventorySuite !== 'all' && t.suite !== inventorySuite) return false;
      if (!q) return true;
      return `${t.id} ${t.name} ${t.prompt} ${t.suite}`.toLowerCase().includes(q);
    });
    $('#inventory-count').textContent = `Showing ${filtered.length} / ${D.tasks.length} tasks`;
    $('#inventory-tbody').innerHTML = filtered.map(t => `
      <tr>
        <td class="align-left"><strong>${esc(t.id)}</strong></td>
        <td class="align-left"><span class="suite-dot" style="color:${suiteColors[t.suite]}"><span class="swatch" style="background:${suiteColors[t.suite]}"></span>${suiteLabels[t.suite]}</span></td>
        <td class="align-left" style="white-space:normal; min-width:190px; font-weight:600">${esc(t.name)}</td>
        <td>${t.n}</td>
        <td>${esc(t.stages)}</td>
        <td class="align-left task-prompt-cell">${esc(t.prompt)}</td>
      </tr>
    `).join('');
  }

  $$('#inventory-filters .pill-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      inventorySuite = btn.dataset.filter;
      renderInventory();
    });
  });
  $('#inventory-search').addEventListener('input', e => {
    inventoryQuery = e.target.value;
    renderInventory();
  });

  // ---------- 5. Interactive Leaderboard ----------
  let activeLb = 'fullshot';
  let perturbSub = 'perturb_static';
  let sortState = { key: null, dir: 'desc' };

  function getLbData() {
    if (activeLb === 'perturb') return D.leaderboards[perturbSub];
    return D.leaderboards[activeLb];
  }

  function renderLeaderboard() {
    $$('#lb-tabs .lb-tab').forEach(btn => btn.classList.toggle('active', btn.dataset.lb === activeLb));
    const subWrap = $('#perturb-subtabs');
    subWrap.style.display = activeLb === 'perturb' ? 'inline-flex' : 'none';
    $$('.sub-pill', subWrap).forEach(btn => btn.classList.toggle('active', btn.dataset.sub === perturbSub));

    const lb = getLbData();
    $('#lb-title').textContent = lb.title;
    $('#lb-note').textContent = lb.note;

    const numericCols = lb.columns.filter(c => c.dir);
    const bestMap = {};
    if (lb.groupedBySuite) {
      ['State', 'Order', 'Count'].forEach(suite => {
        const subRows = lb.rows.filter(r => r.suite === suite);
        numericCols.forEach(c => {
          const vals = subRows.map(r => r[c.key]);
          bestMap[`${suite}:${c.key}`] = c.dir === 'asc' ? Math.min(...vals) : Math.max(...vals);
        });
      });
    } else {
      numericCols.forEach(c => {
        const vals = lb.rows.map(r => r[c.key]);
        bestMap[c.key] = c.dir === 'asc' ? Math.min(...vals) : Math.max(...vals);
      });
    }

    let rows = [...lb.rows];
    if (!lb.groupedBySuite && sortState.key) {
      rows.sort((a, b) => {
        const diff = a[sortState.key] - b[sortState.key];
        return sortState.dir === 'asc' ? diff : -diff;
      });
    }

    const hasGroups = lb.columns.some(c => c.group);
    let theadHtml = '';
    if (hasGroups) {
      const fixedCols = lb.columns.filter(c => !c.group);
      const groups = [];
      lb.columns.filter(c => c.group).forEach(c => {
        const last = groups[groups.length - 1];
        if (last && last.name === c.group) last.cols.push(c);
        else groups.push({ name: c.group, cols: [c] });
      });
      const groupColor = { State: 'var(--state)', Order: 'var(--order)', Count: 'var(--count)' };
      theadHtml = `
        <tr>
          ${fixedCols.map(c => `<th rowspan="2" class="align-left">${esc(c.label)}</th>`).join('')}
          ${groups.map(g => `<th colspan="${g.cols.length}" style="text-align:center; color:${groupColor[g.name] || 'var(--ink)'}; border-bottom:2px solid ${groupColor[g.name] || 'var(--border)'}">${esc(g.name)}</th>`).join('')}
        </tr>
        <tr>
          ${lb.columns.filter(c => c.group).map(c => {
            const active = sortState.key === c.key;
            const arrow = active ? (sortState.dir === 'asc' ? ' ▲' : ' ▼') : '';
            return `<th class="sortable ${active ? 'sort-active' : ''}" data-key="${c.key}" data-default-dir="${c.dir}">${esc(c.label)}${arrow}</th>`;
          }).join('')}
        </tr>
      `;
    } else {
      theadHtml = `
        <tr>
          ${lb.columns.map(c => {
            const cls = c.align === 'left' ? 'align-left' : (lb.groupedBySuite ? '' : 'sortable');
            const active = !lb.groupedBySuite && sortState.key === c.key;
            const arrow = active ? (sortState.dir === 'asc' ? ' ▲' : ' ▼') : '';
            return `<th class="${cls} ${active ? 'sort-active' : ''}" ${c.dir && !lb.groupedBySuite ? `data-key="${c.key}" data-default-dir="${c.dir}"` : ''}>${esc(c.label)}${arrow}</th>`;
          }).join('')}
        </tr>
      `;
    }

    const tbodyHtml = rows.map((r, idx) => {
      const cells = lb.columns.map(c => {
        if (c.key === 'model') return `<td class="align-left"><strong>${esc(r.model)}</strong></td>`;
        if (c.key === 'paradigm') return `<td class="align-left"><span class="paradigm-badge tag-${esc(r.tag)}">${esc(r.paradigm)}</span></td>`;
        if (c.key === 'suite') {
          const prevSuite = idx > 0 ? rows[idx - 1].suite : null;
          if (r.suite === prevSuite) return `<td class="align-left"></td>`;
          const col = suiteColors[r.suite.toLowerCase()] || 'var(--brand)';
          return `<td class="align-left"><span class="suite-dot" style="color:${col}"><span class="swatch" style="background:${col}"></span>${esc(r.suite)}</span></td>`;
        }
        const digits = c.digits || 4;
        const val = r[c.key];
        const bestKey = lb.groupedBySuite ? `${r.suite}:${c.key}` : c.key;
        const isBest = Math.abs(val - bestMap[bestKey]) < 1e-9;
        const formatted = val < 0 ? `−${Math.abs(val).toFixed(digits)}` : val.toFixed(digits);
        return `<td>${isBest ? `<span class="cell-best">${formatted}</span>` : formatted}</td>`;
      }).join('');
      const sep = lb.groupedBySuite && idx > 0 && rows[idx - 1].suite !== r.suite ? 'style="border-top:2px solid var(--border-strong)"' : '';
      return `<tr ${sep}>${cells}</tr>`;
    }).join('');

    $('#lb-thead').innerHTML = theadHtml;
    $('#lb-tbody').innerHTML = tbodyHtml;

    $$('#lb-thead th.sortable').forEach(th => {
      th.addEventListener('click', () => {
        const key = th.dataset.key;
        const defDir = th.dataset.defaultDir || 'desc';
        if (sortState.key === key) {
          sortState.dir = sortState.dir === 'desc' ? 'asc' : 'desc';
        } else {
          sortState = { key, dir: defDir };
        }
        renderLeaderboard();
      });
    });
  }

  $$('#lb-tabs .lb-tab').forEach(btn => {
    btn.addEventListener('click', () => {
      activeLb = btn.dataset.lb;
      sortState = { key: null, dir: 'desc' };
      renderLeaderboard();
    });
  });

  $$('#perturb-subtabs .sub-pill').forEach(btn => {
    btn.addEventListener('click', () => {
      perturbSub = btn.dataset.sub;
      renderLeaderboard();
    });
  });

  $('#metrics-grid').innerHTML = D.metricsCards.map(m => `
    <div class="metric-card">
      <div class="metric-card-top">
        <span class="metric-name">${esc(m.name)} <span class="metric-dir">${esc(m.dir)}</span></span>
        <span class="metric-cat" style="background:${m.catBg}; color:${m.catColor}">${esc(m.category)}</span>
      </div>
      <p class="metric-desc">${esc(m.desc)}</p>
    </div>
  `).join('');

  // ---------- 6. Finding 3 Toggle ----------
  $$('#f3-toggle .pill-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.f3;
      $$('#f3-toggle .pill-btn').forEach(b => b.classList.toggle('active', b.dataset.f3 === mode));
      $('#f3-main-plots').style.display = mode === 'main' ? 'grid' : 'none';
      $('#f3-uniform-plot').style.display = mode === 'uniform' ? 'block' : 'none';
    });
  });

  // ---------- 7. Takeaways 2x2 ----------
  $('#takeaways-grid').innerHTML = D.takeaways.map(t => `
    <article class="takeaway-card" style="border-top-color:${t.accent}">
      <div class="takeaway-num">TAKEAWAY ${esc(t.num)}</div>
      <h3>${esc(t.title)}</h3>
      <p>${esc(t.body)}</p>
    </article>
  `).join('');

  // ---------- 8. Lightbox ----------
  const lbModal = $('#lightbox');
  const lbImg = $('#lightbox-img');
  const lbCap = $('#lightbox-cap');

  function bindZoomables(root = document) {
    $$('.js-zoom', root).forEach(el => {
      if (el.dataset.zoomBound) return;
      el.dataset.zoomBound = '1';
      el.addEventListener('click', () => {
        const img = $('img', el);
        if (!img) return;
        lbImg.src = img.src;
        lbImg.alt = img.alt;
        lbCap.textContent = el.dataset.caption || img.alt || '';
        lbModal.classList.add('open');
      });
    });
  }

  $('#lightbox-close').addEventListener('click', () => lbModal.classList.remove('open'));
  lbModal.addEventListener('click', e => { if (e.target === lbModal) lbModal.classList.remove('open'); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') lbModal.classList.remove('open'); });

  // ---------- 9. Scrollspy ----------
  const navLinks = $$('.nav-links a');
  const sections = navLinks.map(a => $(a.getAttribute('href'))).filter(Boolean);
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(entries => {
      entries.forEach(en => {
        if (en.isIntersecting) {
          navLinks.forEach(a => a.classList.toggle('active', a.getAttribute('href') === `#${en.target.id}`));
        }
      });
    }, { rootMargin: '-25% 0px -65% 0px' });
    sections.forEach(sec => io.observe(sec));
  }

  // ---------- Initialize ----------
  initHeroSyncDemo();
  renderSuites();
  renderInventory();
  renderLeaderboard();
  bindZoomables(document);
})();
