/* ════════════════════════════════════════════════════
   EOXA — script.js
   Loads pronunciation_report.json and renders the UI.
   Written in plain (vanilla) JavaScript — no frameworks.
   ════════════════════════════════════════════════════ */

/* ══════════════════════════════════════════
   SECTION 1 — DOM REFERENCES
   We grab every HTML element we'll need to
   read or modify, and store them in variables.
   document.getElementById(id) returns the
   element whose id="…" matches.
   ══════════════════════════════════════════ */
const loadingScreen = document.getElementById('loading-screen');
const errorScreen = document.getElementById('error-screen');
const mainContent = document.getElementById('main-content');

const errorMsg = document.getElementById('error-msg');
const tryAgainBtn = document.getElementById('try-again-btn');

// ── Capture UI ────────────────────────────────────────────────
const tabRecord = document.getElementById('tab-record');
const tabImport = document.getElementById('tab-import');
const panelRecord = document.getElementById('panel-record');
const panelImport = document.getElementById('panel-import');
const micBtn = document.getElementById('mic-btn');
const recTimer = document.getElementById('rec-timer');
const recStatus = document.getElementById('rec-status');
const stopBtn = document.getElementById('stop-btn');
const dropZone = document.getElementById('drop-zone');
const audioImportInput = document.getElementById('audio-import-input');
const importFilename = document.getElementById('import-filename');
const importBtn = document.getElementById('import-btn');
const statusScreen = document.getElementById('status-screen');

const scoreArc = document.getElementById('score-arc');   // SVG <circle> element
const scoreNumber = document.getElementById('score-number');
const totalErrors = document.getElementById('total-errors');
const severityBadges = document.getElementById('severity-badges');

const transcriptEl = document.getElementById('transcript');

const detailPanel = document.getElementById('detail-panel');
const panelOverlay = document.getElementById('panel-overlay');
const panelWord = document.getElementById('panel-word');
const panelTimestamp = document.getElementById('panel-timestamp');
const panelScore = document.getElementById('panel-score');
const panelErrors = document.getElementById('panel-errors');
const panelClose = document.getElementById('panel-close');


/* ══════════════════════════════════════════
   SECTION 2 — CONSTANTS
   ══════════════════════════════════════════ */

/*
  The SVG circle has radius 55 (set in index.html).
  Circumference = 2 × π × radius  ≈  345.6
  We use this number to control how much of the
  arc ring is drawn (the "dashoffset" trick).
*/
const CIRCUMFERENCE = 2 * Math.PI * 55; // ≈ 345.6


/* ══════════════════════════════════════════
   SECTION 3 — TAB SWITCHING
   Toggles between the Record and Import
   panels inside the capture card.
   ══════════════════════════════════════════ */
tabRecord.addEventListener('click', function () {
  tabRecord.classList.add('active');
  tabRecord.setAttribute('aria-selected', 'true');
  tabImport.classList.remove('active');
  tabImport.setAttribute('aria-selected', 'false');
  panelRecord.classList.remove('hidden');
  panelImport.classList.add('hidden');
});

tabImport.addEventListener('click', function () {
  tabImport.classList.add('active');
  tabImport.setAttribute('aria-selected', 'true');
  tabRecord.classList.remove('active');
  tabRecord.setAttribute('aria-selected', 'false');
  panelImport.classList.remove('hidden');
  panelRecord.classList.add('hidden');
});

tryAgainBtn.addEventListener('click', function () {
  errorScreen.classList.add('hidden');
  loadingScreen.classList.remove('hidden');
});


/* ══════════════════════════════════════════
   SECTION 4 — RECORDING
   Uses the MediaRecorder API to capture
   audio from the user's microphone.
   ══════════════════════════════════════════ */
var mediaRecorder = null;
var recordingChunks = [];
var recordingTimer = null;
var recordingSeconds = 0;
var isRecording = false;

function startRecording() {
  navigator.mediaDevices.getUserMedia({ audio: true })
    .then(function (stream) {
      mediaRecorder = new MediaRecorder(stream);
      recordingChunks = [];

      mediaRecorder.ondataavailable = function (e) {
        if (e.data.size > 0) recordingChunks.push(e.data);
      };

      mediaRecorder.onstop = function () {
        var blob = new Blob(recordingChunks,
          { type: mediaRecorder.mimeType || 'audio/webm' });
        stream.getTracks().forEach(function (t) { t.stop(); });
        uploadAudio(blob, 'recording.webm');
      };

      mediaRecorder.start(250); // collect chunks every 250 ms
      isRecording = true;

      micBtn.classList.add('recording');
      micBtn.setAttribute('aria-label', 'Stop recording');
      recStatus.textContent = 'Recording…';
      stopBtn.classList.remove('hidden');
      stopBtn.disabled = false;

      recordingSeconds = 0;
      recTimer.textContent = '00:00';
      recordingTimer = setInterval(function () {
        recordingSeconds++;
        var m = Math.floor(recordingSeconds / 60);
        var s = recordingSeconds % 60;
        recTimer.textContent =
          (m < 10 ? '0' : '') + m + ':' + (s < 10 ? '0' : '') + s;
      }, 1000);
    })
    .catch(function () {
      recStatus.textContent = 'Microphone access denied — check browser permissions.';
    });
}

function stopRecording() {
  if (!mediaRecorder || mediaRecorder.state === 'inactive') return;
  clearInterval(recordingTimer);
  isRecording = false;
  mediaRecorder.stop();
  micBtn.classList.remove('recording');
  micBtn.setAttribute('aria-label', 'Start recording');
  stopBtn.disabled = true;
  recStatus.textContent = 'Sending for analysis…';
}

micBtn.addEventListener('click', function () {
  if (isRecording) { stopRecording(); } else { startRecording(); }
});

stopBtn.addEventListener('click', stopRecording);


/* ══════════════════════════════════════════
   SECTION 4b — IMPORT
   Handles file selection and drag-and-drop
   for the Import tab.
   ══════════════════════════════════════════ */
var importFile = null;

audioImportInput.addEventListener('change', function (e) {
  var file = e.target.files[0];
  if (!file) return;
  importFile = file;
  importFilename.textContent = '📎 ' + file.name;
  importFilename.classList.remove('hidden');
  importBtn.disabled = false;
});

dropZone.addEventListener('dragover', function (e) {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', function () {
  dropZone.classList.remove('drag-over');
});
dropZone.addEventListener('drop', function (e) {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  var file = e.dataTransfer.files[0];
  if (!file) return;
  if (!file.type.startsWith('audio/')) {
    showError('Please provide an audio file (MP3, WAV, M4A, etc.)');
    return;
  }
  importFile = file;
  importFilename.textContent = '📎 ' + file.name;
  importFilename.classList.remove('hidden');
  importBtn.disabled = false;
});

importBtn.addEventListener('click', function () {
  if (importFile) uploadAudio(importFile, importFile.name);
});


/* ══════════════════════════════════════════
   SECTION 4c — UPLOAD & ANALYSE
   POSTs the audio blob to Flask /analyse,
   waits for the JSON report, then calls
   initApp() to render the results.
   ══════════════════════════════════════════ */
function uploadAudio(blob, filename) {
  statusScreen.classList.remove('hidden');

  var fd = new FormData();
  fd.append('audio', blob, filename);

  fetch('/analyse', { method: 'POST', body: fd })
    .then(function (res) {
      if (!res.ok) {
        return res.json().then(function (err) {
          throw new Error(err.error || ('Server error ' + res.status));
        });
      }
      return res.json();
    })
    .then(function (data) {
      statusScreen.classList.add('hidden');
      initApp(data);
    })
    .catch(function (err) {
      statusScreen.classList.add('hidden');
      showError('Analysis failed: ' + err.message);
    });
}


/* ══════════════════════════════════════════
   SECTION 5 — ERROR HELPER
   Switches the visible screen to the error
   card and displays a message.
   ══════════════════════════════════════════ */
function showError(message) {
  loadingScreen.classList.add('hidden');
  errorScreen.classList.remove('hidden');
  errorMsg.textContent = message;
}


/* ══════════════════════════════════════════
   SECTION 6 — initApp
   Entry point once data is ready.
   Hides loading UI, shows main content,
   then calls the render functions.
   ══════════════════════════════════════════ */
function initApp(data) {
  // Basic sanity check — make sure the JSON has word_scores
  if (!data || !Array.isArray(data.word_scores)) {
    showError('Invalid report format: missing "word_scores" array.');
    return;
  }

  // Hide loading / error screens; reveal main content
  loadingScreen.classList.add('hidden');
  errorScreen.classList.add('hidden');
  mainContent.classList.remove('hidden');

  renderOverallCard(data);
  renderTranscript(data.word_scores);
}


/* ══════════════════════════════════════════
   SECTION 7 — SCORE HELPERS

   scoreClass(n)  → CSS class name for color
   scoreColor(n)  → hex color string
   ══════════════════════════════════════════ */
function scoreClass(score) {
  if (score >= 90) return 'score-green';
  if (score >= 75) return 'score-yellow';
  return 'score-red';
}

function scoreColor(score) {
  if (score >= 90) return '#58CC02'; // green
  if (score >= 75) return '#FFC800'; // yellow
  return '#FF4B4B';                  // red
}


/* ══════════════════════════════════════════
   SECTION 8 — renderOverallCard
   Fills in the top summary card:
   • Animated SVG score ring
   • Numeric score
   • Total errors
   • Severity breakdown badges
   ══════════════════════════════════════════ */
function renderOverallCard(data) {
  var score = Math.round(data.utterance_score);

  /* ── SVG Arc animation ──
     The ring starts with dashoffset = CIRCUMFERENCE (invisible).
     We set it to CIRCUMFERENCE × (1 − score/100).
     The CSS transition animates the change smoothly.

     Example: score 72
       offset = 345.6 × (1 − 0.72) = 345.6 × 0.28 ≈ 96.8
       → 72% of the ring is drawn; 28% remains transparent.
  */
  var offset = CIRCUMFERENCE * (1 - score / 100);
  scoreArc.style.strokeDashoffset = offset;
  scoreArc.style.stroke = scoreColor(score);

  // Centre text
  scoreNumber.textContent = score;
  scoreNumber.style.color = scoreColor(score);

  // Total errors
  totalErrors.textContent = data.total_errors;

  // Severity badges from summary.by_severity
  var bySeverity = (data.summary && data.summary.by_severity)
    ? data.summary.by_severity
    : {};

  var levels = [
    { key: 'major', label: 'Major', cssClass: 'badge-major' },
    { key: 'moderate', label: 'Moderate', cssClass: 'badge-moderate' },
    { key: 'minor', label: 'Minor', cssClass: 'badge-minor' },
  ];

  severityBadges.innerHTML = ''; // clear any previous content

  levels.forEach(function (level) {
    var count = bySeverity[level.key] !== undefined ? bySeverity[level.key] : 0;
    var badge = document.createElement('span');
    badge.className = 'badge ' + level.cssClass;
    badge.textContent = level.label + ': ' + count;
    severityBadges.appendChild(badge);
  });
}


/* ══════════════════════════════════════════
   SECTION 9 — renderTranscript
   Builds the row of coloured word chips.
   One <button> per word in word_scores[].
   ══════════════════════════════════════════ */
function renderTranscript(wordScores) {
  transcriptEl.innerHTML = ''; // clear any previous render

  wordScores.forEach(function (ws, index) {
    /*
      Create a <button> for each word.
      Using <button> instead of <span> gives us
      keyboard accessibility for free (Tab + Enter).
    */
    var chip = document.createElement('button');
    chip.className = 'word-chip ' + scoreClass(ws.score);
    chip.setAttribute('role', 'listitem');
    chip.setAttribute('aria-label', ws.word + ', score ' + Math.round(ws.score));
    chip.dataset.index = index; // store the index so we can look up data later

    // If no errors, add .no-errors so the CSS hides the dot
    if (!ws.errors || ws.errors.length === 0) {
      chip.classList.add('no-errors');
    }

    /*
      innerHTML sets the visible content:
      the word text + a tiny coloured dot.
      The dot is purely decorative (shows there are errors).
    */
    chip.innerHTML =
      escapeHtml(ws.word) +
      '<span class="score-dot" aria-hidden="true"></span>';

    // Clicking opens the detail panel for this word
    chip.addEventListener('click', function () {
      openPanel(ws, chip);
    });

    transcriptEl.appendChild(chip);

    // Add a space between words (except after the last one)
    if (index < wordScores.length - 1) {
      transcriptEl.appendChild(document.createTextNode(' '));
    }
  });
}


/* ══════════════════════════════════════════
   SECTION 10 — openPanel / closePanel
   Shows the detail panel on the right side
   (desktop) or from the bottom (mobile).
   ══════════════════════════════════════════ */
function openPanel(ws, chipEl) {
  // Remove .active from any previously selected chip
  var previousActive = transcriptEl.querySelectorAll('.word-chip.active');
  previousActive.forEach(function (c) { c.classList.remove('active'); });

  // Highlight the clicked chip
  chipEl.classList.add('active');

  // ── Populate the panel header ──
  panelWord.textContent = ws.word;

  var start = ws.timestamp ? ws.timestamp[0] : 0;
  var end = ws.timestamp ? ws.timestamp[1] : 0;
  var duration = typeof ws.duration_s === 'number' ? ws.duration_s.toFixed(2) : '?';

  panelTimestamp.textContent =
    start.toFixed(2) + 's – ' + end.toFixed(2) + 's  ·  ' + duration + 's';

  // ── Score ──
  var rounded = Math.round(ws.score);
  panelScore.textContent = rounded + ' / 100';
  panelScore.style.color = scoreColor(ws.score);

  // ── Error cards ──
  renderPanelErrors(ws.errors || []);

  // ── Show panel + overlay ──
  detailPanel.classList.remove('hidden');
  panelOverlay.classList.remove('hidden');

  /*
    On mobile the panel is position:fixed at the bottom.
    Scroll it into view on desktop (no-op on mobile).
  */
  detailPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function closePanel() {
  detailPanel.classList.add('hidden');
  panelOverlay.classList.add('hidden');

  // Remove the active highlight from the word chip
  var activeChips = transcriptEl.querySelectorAll('.word-chip.active');
  activeChips.forEach(function (c) { c.classList.remove('active'); });
}

// Close button inside the panel
panelClose.addEventListener('click', closePanel);

// Tapping the dark overlay also closes the panel (mobile UX)
panelOverlay.addEventListener('click', closePanel);

// Close with the Escape key (accessibility)
document.addEventListener('keydown', function (e) {
  if (e.key === 'Escape') closePanel();
});


/* ══════════════════════════════════════════
   SECTION 11 — renderPanelErrors
   Builds one card per error entry inside
   the detail panel.
   ══════════════════════════════════════════ */
function renderPanelErrors(errors) {
  panelErrors.innerHTML = ''; // clear previous

  if (errors.length === 0) {
    // No errors — show a green "all good" message
    var msg = document.createElement('p');
    msg.className = 'no-errors-msg';
    msg.textContent = '✓ No errors detected for this word!';
    panelErrors.appendChild(msg);
    return;
  }

  errors.forEach(function (err) {
    var card = document.createElement('div');

    /*
      Determine severity class.
      Fallback to 'minor' if severity is missing or unexpected.
    */
    var sev = ['major', 'moderate', 'minor'].indexOf(err.severity) !== -1
      ? err.severity
      : 'minor';

    card.className = 'error-card severity-' + sev;

    // ── Build the header row (phoneme + type + severity pill) ──
    var phonemeHtml = err.phoneme
      ? '<span class="error-phoneme">' + escapeHtml(err.phoneme) + '</span>'
      : '';

    var typeLabel = err.type || '';
    if (err.subtype) typeLabel += ' · ' + err.subtype;
    var typeHtml = typeLabel
      ? '<span class="error-type-badge">' + escapeHtml(typeLabel) + '</span>'
      : '';

    var sevHtml = '<span class="severity-tag">' + escapeHtml(sev) + '</span>';

    // ── Feedback text ──
    var feedbackHtml =
      '<p class="error-feedback">' +
      escapeHtml(err.feedback || 'No feedback available.') +
      '</p>';

    // ── Expected / observed comparison (optional) ──
    var metaHtml = '';
    if (err.expected || err.observed_like) {
      var parts = [];
      if (err.expected)
        parts.push('Expected: <strong>' + escapeHtml(err.expected) + '</strong>');
      if (err.observed_like)
        parts.push('Observed: <strong>' + escapeHtml(err.observed_like) + '</strong>');
      metaHtml = '<p class="error-meta">' + parts.join(' · ') + '</p>';
    }

    /*
      Assemble the card's inner HTML.
      Note: we use escapeHtml() on all data from the JSON
      to prevent any accidental HTML injection.
    */
    card.innerHTML =
      '<div class="error-header">' +
      phonemeHtml + typeHtml + sevHtml +
      '</div>' +
      feedbackHtml +
      metaHtml;

    panelErrors.appendChild(card);
  });
}


/* ══════════════════════════════════════════
   SECTION 12 — UTILITY: escapeHtml
   Converts characters like < > & " ' into
   safe HTML entities so that text from the
   JSON file cannot accidentally become HTML
   tags in the page.  Always do this when
   inserting user/external data into innerHTML.
   ══════════════════════════════════════════ */
function escapeHtml(str) {
  if (typeof str !== 'string') return String(str);
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
