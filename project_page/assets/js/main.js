/* RoboRAS project page JS: bilingual EN/ZH switcher, lazy loops, promo film chapters & speed,
   scroll-driven 5-stage method stage, dual before/after compare slider, result tabs, lightboxes,
   clipboard copy, and active nav tracking. */
(function () {
  'use strict';

  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));

  const TITLES = {
    en: 'RoboRAS: A Unified Calibration and Domain Randomization System for Zero-Shot Sim-to-Real',
    zh: 'RoboRAS：面向零样本仿真到真机迁移的统一标定与域随机化系统',
  };

  const STEP_LABELS = {
    en: [
      'Scene Real2Sim',
      'Joint Calibration',
      'Godambe Uncertainty',
      'SAEP Error Map',
      'Sim Data & Zero-Shot',
    ],
    zh: [
      '场景 Real2Sim',
      '联合自标定',
      'Godambe 不确定度',
      'SAEP 误差地图',
      '仿真数采与迁移',
    ],
  };

  const CMP_CONFIG = {
    workcell: {
      square: false,
      before: 'media/compare/workcell_real.jpg',
      after: 'media/compare/workcell_sim.jpg',
      labelL: { en: 'Real head camera', zh: '真机头部相机' },
      labelR: { en: 'Calibrated sim twin', zh: '联合标定仿真' },
      caption: {
        en: 'Drag (or swipe) to compare the real dual-arm Piper view with its joint-calibrated digital twin under identical commands (same camera).',
        zh: '左右拖动或滑动对比：同一头部相机视角下，双臂 Piper 真机画面与联合标定数字孪生的像素级重合。',
      },
    },
    reproj: {
      square: true,
      before: 'media/compare/reproj_handeye.jpg',
      after: 'media/compare/reproj_roboras.jpg',
      labelL: { en: 'Hand-eye · 20.1 px RMS', zh: '常规手眼 · 20.1 px RMS' },
      labelR: { en: 'RoboRAS · 1.8 px RMS', zh: 'RoboRAS · 1.8 px RMS' },
      caption: {
        en: 'Held-out Piper ChArUco corner reprojection on the same view: standard hand-eye residual vectors (20.1 px RMS) vs. RoboRAS joint calibration (1.8 px RMS).',
        zh: '同一留出视角下的 ChArUco 角点重投影：常规手眼存在明显误差向量（20.1 px RMS），RoboRAS 联合标定紧贴真实角点（1.8 px RMS）。',
      },
    },
  };

  let currentLang = document.documentElement.dataset.lang === 'zh' ? 'zh' : 'en';
  let currentStep = '1';
  let currentCmp = 'workcell';

  const getVideoSrc = (v) => v.dataset[currentLang === 'zh' ? 'srcZh' : 'srcEn'] || v.dataset.src || '';
  const getVideoPoster = (v) => v.dataset[currentLang === 'zh' ? 'posterZh' : 'posterEn'] || v.dataset.poster || '';

  const attachVideo = (v, forceReload) => {
    const src = getVideoSrc(v);
    const poster = getVideoPoster(v);
    if (poster) v.poster = poster;
    if (src && (forceReload || v.getAttribute('src') !== src)) {
      v.muted = true;
      v.src = src;
    }
  };
  const playLoop = (v) => {
    attachVideo(v, false);
    if (!reduce) v.play().catch(() => {});
  };

  // Observe visible silent looping videos (excluding stage videos managed by scrollytelling)
  const loopObs = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) playLoop(e.target);
      else e.target.pause();
    });
  }, { rootMargin: '160px 0px' });
  $$('video[data-src], video[data-src-en]').forEach((v) => {
    if (!v.closest('.stage') && v.id !== 'film-video') loopObs.observe(v);
  });

  // ---- Method 5-step scrollytelling stage ----
  const stage = $('#stage');
  const stageCaption = $('#stage-caption');
  const stagePills = $$('#stage-pills button');
  const stepItems = $$('#method-steps .step');

  const updateStageCaption = (n) => {
    if (!stageCaption) return;
    const idx = Math.max(1, Math.min(5, Number(n) || 1)) - 1;
    const labels = STEP_LABELS[currentLang] || STEP_LABELS.en;
    stageCaption.textContent = '';
    const b = document.createElement('b');
    b.textContent = `${idx + 1} / 5`;
    stageCaption.append(b, ` · ${labels[idx]}`);
  };

  const showStep = (n) => {
    const key = String(n);
    currentStep = key;
    if (stage) {
      $$('video', stage).forEach((v) => {
        const on = v.dataset.step === key;
        v.classList.toggle('on', on);
        if (on) playLoop(v);
        else v.pause();
      });
    }
    stepItems.forEach((s) => s.classList.toggle('active', s.dataset.step === key));
    stagePills.forEach((p) => p.classList.toggle('active', p.dataset.stepBtn === key));
    updateStageCaption(key);
  };

  if (stage && stepItems.length) {
    const band = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) showStep(e.target.dataset.step);
      });
    }, { rootMargin: '-42% 0px -48% 0px' });
    stepItems.forEach((s) => {
      band.observe(s);
      s.addEventListener('click', () => showStep(s.dataset.step));
    });
    stagePills.forEach((p) => {
      p.addEventListener('click', () => {
        const n = p.dataset.stepBtn;
        showStep(n);
        const target = stepItems.find((s) => s.dataset.step === n);
        if (target && window.innerWidth <= 1040) {
          target.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'nearest' });
        }
      });
    });
    new IntersectionObserver(([e]) => {
      const onVid = $('video.on', stage);
      if (onVid) {
        if (e.isIntersecting) playLoop(onVid);
        else onVid.pause();
      }
    }).observe(stage);
    showStep('1');
  }

  // Hero mosaic tiles jump straight to corresponding method step
  $$('.mosaic-tile[data-jump-step]').forEach((tile) => {
    tile.addEventListener('click', () => {
      showStep(tile.dataset.jumpStep);
    });
  });

  // ---- Promo film chapters & playback speed ----
  const filmVideo = $('#film-video');
  const filmChaps = $$('#film-chapters .chap-btn');
  const filmSpeeds = $$('#film-speeds .speed-btn');

  if (filmVideo) {
    const getFilmRate = () => {
      const on = filmSpeeds.find((b) => b.getAttribute('aria-pressed') === 'true');
      return on ? (Number(on.dataset.rate) || 1) : 1;
    };
    filmSpeeds.forEach((b) => {
      b.addEventListener('click', () => {
        const r = Number(b.dataset.rate) || 1;
        filmVideo.playbackRate = r;
        filmSpeeds.forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      });
    });
    filmChaps.forEach((b) => {
      b.addEventListener('click', () => {
        const sec = Number(b.dataset.seek) || 0;
        const apply = () => {
          try { filmVideo.currentTime = sec; } catch (_) {}
          filmVideo.playbackRate = getFilmRate();
          filmVideo.play().catch(() => {});
        };
        if (filmVideo.readyState >= 1) apply();
        else {
          filmVideo.addEventListener('loadedmetadata', apply, { once: true });
          filmVideo.load();
        }
      });
    });
    filmVideo.addEventListener('timeupdate', () => {
      const t = filmVideo.currentTime || 0;
      let active = filmChaps[0];
      filmChaps.forEach((b) => {
        if (t >= Number(b.dataset.seek) - 0.15) active = b;
      });
      filmChaps.forEach((b) => b.classList.toggle('active', b === active));
    });
  }

  // ---- Dual Before / After Compare Slider ----
  const cmp = $('#compare-slider');
  const cmpRange = cmp && $('input[type="range"]', cmp);
  const cmpBefore = $('#cmp-before');
  const cmpAfter = $('#cmp-after');
  const cmpLabelL = $('#cmp-label-l');
  const cmpLabelR = $('#cmp-label-r');
  const cmpCaption = $('#cmp-caption');
  const cmpTabs = $$('#compare-tabs button');

  const updateCompareText = () => {
    const cfg = CMP_CONFIG[currentCmp];
    if (!cfg) return;
    if (cmpLabelL) cmpLabelL.textContent = cfg.labelL[currentLang];
    if (cmpLabelR) cmpLabelR.textContent = cfg.labelR[currentLang];
    if (cmpCaption) cmpCaption.textContent = cfg.caption[currentLang];
  };

  if (cmp && cmpRange) {
    const setPos = () => cmp.style.setProperty('--pos', `${cmpRange.value}%`);
    cmpRange.addEventListener('input', setPos);
    setPos();

    cmpTabs.forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.cmp;
        const cfg = CMP_CONFIG[key];
        if (!cfg) return;
        currentCmp = key;
        cmpTabs.forEach((x) => x.setAttribute('aria-selected', String(x === btn)));
        cmp.classList.toggle('is-square', Boolean(cfg.square));
        if (cmpBefore) cmpBefore.src = cfg.before;
        if (cmpAfter) cmpAfter.src = cfg.after;
        cmpRange.value = '50';
        setPos();
        updateCompareText();
      });
    });
  }

  // ---- Quantitative Result Table Tabs ----
  const resultTabs = $$('#result-tabs button');
  const resultPanels = $$('.result-panel[data-rpanel]');
  resultTabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.rtab;
      resultTabs.forEach((x) => x.setAttribute('aria-selected', String(x === btn)));
      resultPanels.forEach((p) => { p.hidden = p.dataset.rpanel !== target; });
    });
  });

  // ---- Language Switcher (EN / 中文) ----
  const langBtns = $$('[data-lang-btn]');
  const setLang = (lang, persist) => {
    const next = lang === 'zh' ? 'zh' : 'en';
    currentLang = next;
    document.documentElement.lang = next === 'zh' ? 'zh-CN' : 'en';
    document.documentElement.dataset.lang = next;
    document.title = TITLES[next];
    langBtns.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.langBtn === next)));
    if (persist) {
      try { localStorage.setItem('roboras_lang', next); } catch (_) {}
    }

    // Swap promo film preserving playback time & play/pause state
    if (filmVideo) {
      const nextSrc = getVideoSrc(filmVideo);
      const nextPoster = getVideoPoster(filmVideo);
      if (nextPoster) filmVideo.poster = nextPoster;
      if (nextSrc && filmVideo.getAttribute('src') !== nextSrc) {
        const wasPaused = filmVideo.paused;
        const t = filmVideo.currentTime || 0;
        const rate = filmVideo.playbackRate || 1;
        filmVideo.src = nextSrc;
        filmVideo.load();
        filmVideo.addEventListener('loadedmetadata', () => {
          try { if (t > 0.2) filmVideo.currentTime = t; } catch (_) {}
          filmVideo.playbackRate = rate;
          if (!wasPaused) filmVideo.play().catch(() => {});
        }, { once: true });
      }
    }

    // Swap bilingual silent loop videos (DR, diff, 3-platform self-calib)
    $$('video[data-src-en][data-src-zh]').forEach((v) => {
      if (v.id === 'film-video') return;
      const shouldPlay = v.closest('.stage') ? v.classList.contains('on') : !v.paused;
      const nextSrc = getVideoSrc(v);
      const nextPoster = getVideoPoster(v);
      if (nextPoster) v.poster = nextPoster;
      if (v.getAttribute('src') && v.getAttribute('src') !== nextSrc) {
        v.src = nextSrc;
        if (shouldPlay && !reduce) v.play().catch(() => {});
      }
    });

    updateStageCaption(currentStep);
    updateCompareText();
  };

  langBtns.forEach((b) => {
    b.addEventListener('click', () => setLang(b.dataset.langBtn, true));
  });
  setLang(currentLang, false);

  // ---- Image Lightbox (paper figures) ----
  const lb = $('#lightbox');
  if (lb) {
    const lbImg = $('img', lb);
    const lbCap = $('.lb-caption', lb);
    const openLb = (src, text) => {
      lbImg.src = src;
      lbImg.alt = text;
      lbCap.textContent = text;
      if (!lb.open) lb.showModal();
    };
    $('.lb-close', lb).addEventListener('click', () => lb.close());
    lb.addEventListener('click', (e) => { if (e.target === lb) lb.close(); });
    $$('.paper-fig img').forEach((img) => {
      img.tabIndex = 0;
      img.setAttribute('role', 'button');
      const open = () => {
        const fig = img.closest('figure');
        const cap = fig && fig.querySelector('figcaption');
        const text = cap ? cap.innerText.replace(/\s+/g, ' ').trim() : img.alt;
        openLb(img.currentSrc || img.src, text);
      };
      img.addEventListener('click', open);
      img.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); }
      });
    });
  }

  // ---- Video Lightbox (3 robot portrait cards) ----
  const vlb = $('#video-lightbox');
  const vlbVideo = $('#vlb-video');
  const vlbTitle = $('#vlb-title');
  const vlbMeta = $('#vlb-meta');
  if (vlb && vlbVideo) {
    const closeVlb = () => {
      vlbVideo.pause();
      vlbVideo.removeAttribute('src');
      vlbVideo.load();
      if (vlb.open) vlb.close();
    };
    $('.lb-close', vlb).addEventListener('click', closeVlb);
    vlb.addEventListener('click', (e) => { if (e.target === vlb) closeVlb(); });
    vlb.addEventListener('cancel', (e) => { e.preventDefault(); closeVlb(); });

    $$('.robot[data-open-video]').forEach((card) => {
      card.tabIndex = 0;
      card.setAttribute('role', 'button');
      const open = () => {
        vlbTitle.textContent = card.dataset[currentLang === 'zh' ? 'titleZh' : 'titleEn'] || '';
        vlbMeta.textContent = card.dataset[currentLang === 'zh' ? 'metaZh' : 'metaEn'] || '';
        vlbVideo.poster = card.dataset.poster || '';
        vlbVideo.src = card.dataset.openVideo;
        vlb.showModal();
        vlbVideo.play().catch(() => {});
      };
      card.addEventListener('click', open);
      card.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); }
      });
    });
  }

  // ---- Clipboard copy (CLI & BibTeX) ----
  $$('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const node = $(`#${btn.dataset.copy}`);
      if (!node) return;
      try {
        await navigator.clipboard.writeText(node.textContent);
      } catch (_) {
        const range = document.createRange();
        range.selectNodeContents(node);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        document.execCommand('copy');
        sel.removeAllRanges();
      }
      const prevEn = $('.i18n-en', btn);
      const prevZh = $('.i18n-zh', btn);
      btn.classList.add('done');
      if (prevEn) prevEn.textContent = 'Copied';
      if (prevZh) prevZh.textContent = '已复制';
      setTimeout(() => {
        btn.classList.remove('done');
        if (prevEn) prevEn.textContent = 'Copy';
        if (prevZh) prevZh.textContent = '复制';
      }, 1600);
    });
  });

  // ---- Active section highlight in navbar ----
  const navLinks = $$('.nav-sections a');
  const navObs = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) {
        navLinks.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === `#${e.target.id}`));
      }
    });
  }, { rootMargin: '-38% 0px -56% 0px' });
  navLinks.forEach((a) => {
    const target = $(a.getAttribute('href'));
    if (target) navObs.observe(target);
  });
})();
