/**
 * ╔══════════════════════════════════════════════════════════════╗
 * ║  LegalAI Case Triage System · Dashboard JS v2.0              ║
 * ║  static/js/dashboard.js                                      ║
 * ║                                                              ║
 * ║  Sections                                                    ║
 * ║  ──────────────────────────────────────────────────────────  ║
 * ║  1. State & Constants                                        ║
 * ║  2. Demo Data                                                ║
 * ║  3. Utilities                                                ║
 * ║  4. Loading Bar + Live Clock                                 ║
 * ║  5. Navigation (SPA routing)                                 ║
 * ║  6. Toast Notification System                                ║
 * ║  7. Notification Panel                                       ║
 * ║  8. Chart Engine (Chart.js)                                  ║
 * ║  9. Main Table (filter / sort / paginate)                    ║
 * ║  10. Registry Table                                          ║
 * ║  11. Case Detail Side Panel                                  ║
 * ║  12. Priority Override Modal                                 ║
 * ║  13. Cause List Generator                                    ║
 * ║  14. Analytics Page                                          ║
 * ║  15. Audit Log                                               ║
 * ║  16. Settings                                                ║
 * ║  17. Command Palette                                         ║
 * ║  18. CSV Export                                              ║
 * ║  19. Keyboard Shortcuts                                      ║
 * ║  20. Global Event Delegation                                 ║
 * ║  21. App Init                                                ║
 * ╚══════════════════════════════════════════════════════════════╝
 */

'use strict';

/* ================================================================
   1. STATE & CONSTANTS
   ================================================================ */
const STATE = {
  page:    'dashboard',
  table:   { page: 1, perPage: 10, sort: { col: 'priority', dir: 'desc' }, filters: { type:'', level:'', court:'', search:'' } },
  registry:{ page: 1, perPage: 10, search: '', status: '' },
  charts:  {},
  cmdOpen: false,
  notifOpen: false,
  selectedCase: null,
};

const PRIORITY_ORDER = ['IMMEDIATE','CRITICAL','HIGH','MEDIUM','LOW','ROUTINE'];

const PRIORITY_COLORS = {
  IMMEDIATE: 'var(--red)',    CRITICAL: 'var(--orange)',
  HIGH:      'var(--amber)',  MEDIUM:   'var(--sky)',
  LOW:       'var(--teal)',   ROUTINE:  'var(--t2)',
};

/* ================================================================
   2. DEMO DATA
   ================================================================ */
const CASES = [
  { id:'C001', num:'CRL.A. 1234/2023', title:'State v. Ram Singh',                           court:'Supreme Court',  type:'criminal',       filed:'2023-01-15', status:'Pending',  priority:92, level:'IMMEDIATE', custody:400, maxSent:365, hasLawyer:false, section:'302 IPC',              entities:['Ram Singh','Sec. 302 IPC','Supreme Court','2023-01-15'], deadlines:[{name:'Next Hearing',date:'2024-04-10',days:5,color:'var(--red)'},{name:'Legal Aid Deadline',date:'2024-04-05',days:0,color:'var(--red)'}],  summary:'Criminal appeal under Section 302 IPC. Appellant Ram Singh has been in judicial custody for 400 days, significantly exceeding the maximum sentence. No legal representation has been secured. Court must assign legal aid counsel suo motu under Article 39A.' },
  { id:'C002', num:'BAIL. 456/2023',   title:'Shyam Lal v. State of Delhi',                  court:'Delhi HC',        type:'bail',           filed:'2023-03-20', status:'Hearing',  priority:78, level:'CRITICAL',  custody:180, maxSent:730, hasLawyer:true,  section:'439 CrPC',             entities:['Shyam Lal','Sec. 439 CrPC','Delhi HC'],                   deadlines:[{name:'Bail Hearing',date:'2024-04-12',days:7,color:'var(--amber)'}],                                                                          summary:'Bail application under Section 439 CrPC. Accused in custody 180 days. Represented by advocate; listed for hearing. Prior rejection cited flight risk; fresh application presents new sureties.' },
  { id:'C003', num:'CIVIL. 789/2022',  title:'ABC Corp. v. XYZ Ltd.',                         court:'Bombay HC',       type:'civil',          filed:'2022-06-10', status:'Hearing',  priority:42, level:'MEDIUM',    custody:0,   maxSent:0,   hasLawyer:true,  section:'Specific Relief Act',  entities:['ABC Corporation','XYZ Limited','Specific Relief Act'],     deadlines:[{name:'Written Statement',date:'2024-05-01',days:26,color:'var(--sky)'}],                                                                    summary:'Civil suit for specific performance of a 2021 commercial development agreement. Both parties represented. At written statement stage.' },
  { id:'C004', num:'WP. 101/2023',     title:'PIL — Prison Reform Trust v. Union of India',   court:'Supreme Court',  type:'constitutional', filed:'2023-02-01', status:'Pending',  priority:85, level:'CRITICAL',  custody:0,   maxSent:0,   hasLawyer:true,  section:'Article 21',           entities:['Article 21','Constitution','Union of India'],              deadlines:[{name:'Affidavit Due',date:'2024-04-15',days:10,color:'var(--amber)'}],                                                                       summary:'Public interest litigation raising systemic concerns about undertrial prisoner conditions. Alleges violations of Article 21. Bench constituted; compliance reports directed from Union and State governments.' },
  { id:'C005', num:'CRL.A. 2210/2023', title:'Meena Devi v. State of Uttar Pradesh',          court:'Allahabad HC',   type:'criminal',       filed:'2023-04-10', status:'Pending',  priority:96, level:'IMMEDIATE', custody:510, maxSent:365, hasLawyer:false, section:'498A IPC',             entities:['Meena Devi','Sec. 498A IPC','Uttar Pradesh'],              deadlines:[{name:'Custody Review',date:'2024-04-06',days:1,color:'var(--red)'},{name:'Legal Aid Assignment',date:'2024-04-05',days:0,color:'var(--red)'}], summary:'Criminal appeal under Section 498A IPC. Custody of 510 days far exceeds maximum sentence. No legal aid assigned. Highest urgency — immediate release or legal aid assignment required.' },
  { id:'C006', num:'BAIL. 881/2023',   title:'Rajan Pillai v. State of Kerala',               court:'Madras HC',       type:'bail',           filed:'2023-06-15', status:'Pending',  priority:66, level:'HIGH',      custody:95,  maxSent:300, hasLawyer:false, section:'437 CrPC',             entities:['Rajan Pillai','Kerala','Sec. 437 CrPC'],                  deadlines:[{name:'Bail Hearing',date:'2024-04-18',days:13,color:'var(--amber)'}],                                                                       summary:'Bail application under Section 437 CrPC. Undertrial in custody 95 days. No legal representation. Approaching one-third of maximum sentence.' },
  { id:'C007', num:'WP. 344/2022',     title:'Anwar Hussain v. State of Maharashtra',         court:'Delhi HC',        type:'constitutional', filed:'2022-11-20', status:'Decided',  priority:18, level:'ROUTINE',   custody:0,   maxSent:0,   hasLawyer:true,  section:'Article 19',           entities:['Anwar Hussain','Article 19','Maharashtra'],                deadlines:[],                                                                                                                                                  summary:'Writ petition challenging press freedom restriction under Article 19(1)(a). Decided in favour of petitioner. State directed to withdraw the challenged order within 8 weeks. Case closed.' },
  { id:'C008', num:'CRL.A. 3311/2023', title:'State of Maharashtra v. Priya Nair',            court:'Bombay HC',       type:'criminal',       filed:'2023-08-01', status:'Hearing',  priority:71, level:'HIGH',      custody:200, maxSent:730, hasLawyer:true,  section:'307 IPC',              entities:['Priya Nair','Sec. 307 IPC','Bombay HC'],                   deadlines:[{name:'Charge Framing',date:'2024-04-22',days:17,color:'var(--sky)'}],                                                                       summary:'Criminal appeal under Section 307 IPC (attempt to murder). Accused in custody 200 days. Trial at charge-framing stage. Represented by legal aid counsel.' },
  { id:'C009', num:'CIVIL. 120/2023',  title:'Rakesh Kumar v. Delhi Housing Board',            court:'Delhi HC',        type:'civil',          filed:'2023-05-05', status:'Pending',  priority:22, level:'LOW',       custody:0,   maxSent:0,   hasLawyer:true,  section:'Transfer of Property Act', entities:['Rakesh Kumar','Delhi Housing Board'],                    deadlines:[{name:'Reply to Notice',date:'2024-05-10',days:35,color:'var(--teal)'}],                                                                     summary:'Civil petition challenging an eviction notice issued by the Delhi Housing Board. Pre-admission stage.' },
  { id:'C010', num:'BAIL. 991/2023',   title:'Kaveri Bai v. State of Madhya Pradesh',         court:'Supreme Court',  type:'bail',           filed:'2023-07-22', status:'Pending',  priority:88, level:'CRITICAL',  custody:320, maxSent:365, hasLawyer:false, section:'439 CrPC',             entities:['Kaveri Bai','Madhya Pradesh','Sec. 439 CrPC'],             deadlines:[{name:'Bail Hearing',date:'2024-04-08',days:3,color:'var(--red)'}],                                                                          summary:'Bail application. Kaveri Bai in custody 320 of 365 max days. No legal representation. Highest risk of illegal continued detention without immediate legal aid intervention.' },
  { id:'C011', num:'WP. 567/2023',     title:'Citizens Forum for Rights v. Municipal Corp.',  court:'Bombay HC',       type:'constitutional', filed:'2023-09-10', status:'Hearing',  priority:53, level:'MEDIUM',    custody:0,   maxSent:0,   hasLawyer:true,  section:'Article 14',           entities:['Citizens Forum','Municipal Corporation','Article 14'],    deadlines:[{name:'Compliance Affidavit',date:'2024-04-25',days:20,color:'var(--sky)'}],                                                                 summary:'Writ petition challenging arbitrary demolition notices without due process. Article 14 challenge. Interim stay granted; compliance hearing scheduled.' },
  { id:'C012', num:'CRL.A. 4452/2023', title:'State of Delhi v. Suresh Goswami',              court:'Delhi HC',        type:'criminal',       filed:'2023-10-01', status:'Pending',  priority:79, level:'CRITICAL',  custody:160, maxSent:300, hasLawyer:false, section:'376 IPC',              entities:['Suresh Goswami','Sec. 376 IPC','Delhi HC'],                deadlines:[{name:'Legal Aid Assignment',date:'2024-04-05',days:0,color:'var(--red)'},{name:'Hearing Date',date:'2024-04-14',days:9,color:'var(--amber)'}], summary:'Criminal appeal under Section 376 IPC. 160 days custody. No confirmed legal representation. Legal aid must be assigned before next hearing.' },
];

const AUDIT_DATA = [
  { type:'override', title:'Priority Override — CRL.A. 1234/2023',      detail:'Escalated to IMMEDIATE · Custody exceeds max sentence',           time:'Today, 09:14 AM',         user:'J. R. Krishnan' },
  { type:'export',   title:'Cause List Generated & Exported',            detail:'47 cases · Supreme Court · PDF Format',                           time:'Today, 08:45 AM',         user:'Registrar' },
  { type:'view',     title:'Case Detail Accessed — BAIL. 991/2023',      detail:'Full AI analysis reviewed',                                       time:'Today, 08:30 AM',         user:'S. Menon, Registrar' },
  { type:'override', title:'Priority Override — BAIL. 881/2023',         detail:'Escalated to HIGH · No legal representation detected',            time:'Yesterday, 17:22',        user:'AI System' },
  { type:'system',   title:'AI Model Retrained — Module B',               detail:'Priority Calculator updated · v2.3.1 deployed',                  time:'Yesterday, 14:00',        user:'System Admin' },
  { type:'view',     title:'Analytics Dashboard Accessed',                detail:'Monthly trend analysis',                                         time:'Yesterday, 11:30',        user:'J. R. Krishnan' },
  { type:'export',   title:'Full Registry CSV Export',                    detail:'247 cases exported · All fields',                                 time:'2 days ago, 10:30',       user:'Registrar' },
  { type:'override', title:'Priority Override — WP. 344/2022',            detail:'Downgraded to ROUTINE · Case decided and closed',                 time:'3 days ago, 16:05',       user:'J. R. Krishnan' },
  { type:'error',    title:'Module C Warning — Summarizer',               detail:'Low confidence summary detected for CIVIL. 789/2022',             time:'3 days ago, 09:15',       user:'System' },
  { type:'system',   title:'Scheduled Cause List — Supreme Court',        detail:'Auto-generated and emailed · 32 cases',                          time:'4 days ago, 08:01',       user:'System (Cron)' },
];

const NOTIFICATIONS = [
  { text:'IMMEDIATE case: Meena Devi v. State of UP — no legal aid assigned', time:'Just now',   color:'var(--red)' },
  { text:'Kaveri Bai custody at 320/365 days — critical threshold reached',   time:'5m ago',     color:'var(--orange)' },
  { text:'Cause list generated for Supreme Court (Apr 10)',                    time:'22m ago',    color:'var(--teal)' },
  { text:'AI Module B retrained — accuracy improved to 91.8%',                time:'2h ago',     color:'var(--sky)' },
];

/* ================================================================
   3. UTILITIES
   ================================================================ */
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
function fmtDate(d) {
  const [y,m,day] = d.split('-');
  return `${day} ${['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][+m-1]} ${y}`;
}
function scoreColor(s) {
  if (s>=88) return 'var(--red)';
  if (s>=70) return 'var(--orange)';
  if (s>=55) return 'var(--amber)';
  if (s>=40) return 'var(--sky)';
  return 'var(--teal)';
}

/* ================================================================
   4. LOADING BAR + LIVE CLOCK
   ================================================================ */
function loadStart() {
  const b = $('loading-bar');
  if (!b) return;
  b.style.opacity = '1'; b.style.width = '0';
  setTimeout(() => b.style.width = '72%', 20);
}
function loadDone() {
  const b = $('loading-bar');
  if (!b) return;
  b.style.width = '100%';
  setTimeout(() => b.style.opacity = '0', 300);
}
function startClock() {
  const tick = () => {
    const el = $('live-clock'); if (!el) return;
    const n = new Date();
    el.textContent = n.toLocaleDateString('en-IN',{day:'2-digit',month:'short',year:'numeric'})
      + '  ' + n.toLocaleTimeString('en-IN',{hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false});
  };
  tick(); setInterval(tick, 1000);
}

/* ================================================================
   5. NAVIGATION
   ================================================================ */
function navigate(page, el) {
  loadStart();
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  const target = $('page-' + page);
  if (target) target.classList.add('active');
  if (el) el.classList.add('active');
  STATE.page = page;
  const bc = $('breadcrumb-cur');
  if (bc) bc.textContent = el?.querySelector('.nav-text')?.textContent || page;
  // Page-specific init
  if (page === 'causelist') initCauseList();
  if (page === 'cases')     renderRegistry();
  if (page === 'analytics') initAnalytics();
  if (page === 'audit')     renderAudit();
  setTimeout(loadDone, 300);
}

/* ================================================================
   6. TOAST SYSTEM
   ================================================================ */
let _tid = 0;
function toast(title, msg, type = 'success') {
  const stack = $('toast-stack'); if (!stack) return;
  const icons = { success:'bi-check-circle-fill', error:'bi-x-circle-fill', info:'bi-info-circle-fill', warning:'bi-exclamation-triangle-fill' };
  const id = ++_tid;
  const div = document.createElement('div');
  div.className = `toast ${type}`; div.id = `toast-${id}`;
  div.innerHTML = `
    <div class="toast-ico"><i class="bi ${icons[type]||icons.info}"></i></div>
    <div class="toast-content"><div class="toast-title">${esc(title)}</div><div class="toast-msg">${esc(msg)}</div></div>
    <div class="toast-x" onclick="dismissToast(${id})"><i class="bi bi-x"></i></div>
    <div class="toast-bar"></div>`;
  stack.appendChild(div);
  requestAnimationFrame(() => requestAnimationFrame(() => div.classList.add('show')));
  setTimeout(() => dismissToast(id), 4500);
}
function dismissToast(id) {
  const el = $(`toast-${id}`); if (!el) return;
  el.classList.remove('show');
  setTimeout(() => el.remove(), 380);
}

/* ================================================================
   7. NOTIFICATIONS
   ================================================================ */
function toggleNotif() {
  const p = $('notif-panel'); if (!p) return;
  STATE.notifOpen = !STATE.notifOpen;
  p.classList.toggle('open', STATE.notifOpen);
}
function renderNotif() {
  const c = $('notif-list'); if (!c) return;
  c.innerHTML = NOTIFICATIONS.map(n => `
    <div class="notif-item">
      <div class="notif-dot" style="background:${n.color}"></div>
      <div><div class="notif-text">${esc(n.text)}</div><div class="notif-time">${n.time}</div></div>
    </div>`).join('');
}

/* ================================================================
   8. CHARTS
   ================================================================ */
const CHART_OPTS = {
  responsive: true, maintainAspectRatio: false,
  plugins: {
    legend: { labels: { color:'#5a6a82', font:{family:'Sora',size:12}, boxWidth:10, padding:16 } },
    tooltip: { backgroundColor:'#1e293b', borderColor:'rgba(255,255,255,.09)', borderWidth:1, titleColor:'#e2e8f4', bodyColor:'#94a3b8', padding:10, cornerRadius:8 }
  }
};

function initDashboardCharts() {
  // Priority bar
  const c1 = $('priorityChart');
  if (c1 && !STATE.charts.priority) {
    STATE.charts.priority = new Chart(c1, {
      type: 'bar',
      data: {
        labels: PRIORITY_ORDER,
        datasets: [{
          data: [5,18,34,72,82,36],
          backgroundColor: ['rgba(224,82,82,.75)','rgba(232,129,74,.75)','rgba(232,184,74,.75)','rgba(74,157,224,.75)','rgba(56,191,164,.75)','rgba(90,106,130,.5)'],
          borderRadius: 6, borderSkipped: false,
          hoverBackgroundColor: ['#e05252','#e8814a','#e8b84a','#4a9de0','#38bfa4','#5a6a82'],
        }]
      },
      options: {
        ...CHART_OPTS,
        plugins: { ...CHART_OPTS.plugins, legend: { display: false } },
        scales: {
          x: { ticks:{color:'#5a6a82',font:{size:10.5}}, grid:{color:'rgba(255,255,255,.03)'}, border:{color:'transparent'} },
          y: { ticks:{color:'#5a6a82',font:{size:10.5}}, grid:{color:'rgba(255,255,255,.04)'}, border:{color:'transparent'} }
        }
      }
    });
  }
  // Type doughnut
  const c2 = $('typeChart');
  if (c2 && !STATE.charts.type) {
    STATE.charts.type = new Chart(c2, {
      type: 'doughnut',
      data: {
        labels: ['Criminal','Civil','Constitutional','Bail','Writ'],
        datasets: [{ data:[98,54,31,47,17], backgroundColor:['rgba(224,82,82,.8)','rgba(74,157,224,.8)','rgba(201,162,76,.8)','rgba(232,129,74,.8)','rgba(56,191,164,.8)'], borderWidth:0, hoverOffset:8 }]
      },
      options: { ...CHART_OPTS, cutout: '65%' }
    });
  }
}

function initAnalyticsCharts() {
  // Trend line
  const c3 = $('trendChart');
  if (c3 && !STATE.charts.trend) {
    STATE.charts.trend = new Chart(c3, {
      type: 'line',
      data: {
        labels: ['Sep','Oct','Nov','Dec','Jan','Feb','Mar'],
        datasets: [
          { label:'IMMEDIATE', data:[2,4,3,6,5,4,5],     borderColor:'#e05252', backgroundColor:'rgba(224,82,82,.07)',  tension:.45, fill:true, pointRadius:4, pointHoverRadius:6, pointBackgroundColor:'#e05252' },
          { label:'CRITICAL',  data:[8,11,10,14,13,10,13], borderColor:'#e8814a', backgroundColor:'rgba(232,129,74,.05)', tension:.45, fill:true, pointRadius:4, pointHoverRadius:6, pointBackgroundColor:'#e8814a' },
          { label:'HIGH',      data:[18,22,20,28,26,24,34], borderColor:'#e8b84a', backgroundColor:'rgba(232,184,74,.04)', tension:.45, fill:true, pointRadius:4, pointHoverRadius:6, pointBackgroundColor:'#e8b84a' },
        ]
      },
      options: { ...CHART_OPTS, scales: { x:{ticks:{color:'#5a6a82',font:{size:10.5}},grid:{color:'rgba(255,255,255,.03)'},border:{color:'transparent'}}, y:{ticks:{color:'#5a6a82',font:{size:10.5}},grid:{color:'rgba(255,255,255,.04)'},border:{color:'transparent'}} } }
    });
  }
  // Aid doughnut
  const c4 = $('aidChart');
  if (c4 && !STATE.charts.aid) {
    STATE.charts.aid = new Chart(c4, {
      type: 'doughnut',
      data: {
        labels: ['Represented','Needs Legal Aid','Pending Verification'],
        datasets: [{ data:[183,31,33], backgroundColor:['rgba(56,191,164,.8)','rgba(224,82,82,.8)','rgba(232,184,74,.6)'], borderWidth:0, hoverOffset:8 }]
      },
      options: { ...CHART_OPTS, cutout: '62%' }
    });
  }
}

/* ================================================================
   9. MAIN TABLE
   ================================================================ */
function getFiltered() {
  let data = [...CASES];
  const { type, level, court, search } = STATE.table.filters;
  if (type)   data = data.filter(c => c.type === type);
  if (level)  data = data.filter(c => c.level === level);
  if (court)  data = data.filter(c => c.court === court);
  if (search) { const q = search.toLowerCase(); data = data.filter(c => [c.num,c.title,c.court,c.section].some(v => v.toLowerCase().includes(q))); }
  const { col, dir } = STATE.table.sort;
  data.sort((a,b) => {
    let av = a[col], bv = b[col];
    if (typeof av === 'string') { av = av.toLowerCase(); bv = bv.toLowerCase(); }
    return dir==='asc' ? (av>bv?1:-1) : (av<bv?1:-1);
  });
  return data;
}

function readFilters() {
  STATE.table.filters = {
    type:   $('f-type')?.value   || '',
    level:  $('f-prio')?.value   || '',
    court:  $('f-court')?.value  || '',
    search: $('f-search')?.value || '',
  };
}

function applyFilters() { STATE.table.page = 1; readFilters(); renderTable(); }

function clearFilters() {
  ['f-type','f-prio','f-court','f-search'].forEach(id => { const el=$(id); if(el) el.value=''; });
  STATE.table.filters = { type:'', level:'', court:'', search:'' };
  STATE.table.page = 1; renderTable();
}

function setSort(col) {
  if (STATE.table.sort.col === col) STATE.table.sort.dir = STATE.table.sort.dir==='asc'?'desc':'asc';
  else { STATE.table.sort.col = col; STATE.table.sort.dir = 'desc'; }
  renderTable();
}

function renderTable() {
  const data  = getFiltered();
  const total = data.length;
  const { page: pg, perPage: pp } = STATE.table;
  const pages = Math.max(1, Math.ceil(total/pp));
  const slice = data.slice((pg-1)*pp, pg*pp);

  const cntEl = $('case-count');
  if (cntEl) cntEl.textContent = `${total} cases`;

  const tbody = $('main-tbody'); if (!tbody) return;
  if (!slice.length) {
    tbody.innerHTML = `<tr><td colspan="9" style="padding:44px;text-align:center;color:var(--t2)"><div style="font-size:28px;margin-bottom:8px;opacity:.3">⚖</div>No cases match current filters.</td></tr>`;
  } else {
    tbody.innerHTML = slice.map(c => `
      <tr class="r-${c.level}" onclick="openPanel('${c.id}')">
        <td><span class="case-num">${esc(c.num)}</span></td>
        <td><div class="case-title-cell" title="${esc(c.title)}">${esc(c.title)}</div></td>
        <td><span class="court-pill">${esc(c.court)}</span></td>
        <td><span class="badge b-type">${esc(c.type)}</span></td>
        <td><div class="score-row"><div class="score-track"><div class="score-fill" style="width:${c.priority}%;background:${scoreColor(c.priority)}"></div></div><span class="score-val">${c.priority}</span></div></td>
        <td><span class="badge b-${c.level}">${c.level}</span></td>
        <td>${c.hasLawyer
          ? '<span class="badge b-ok"><i class="bi bi-check-circle-fill"></i> Represented</span>'
          : '<span class="badge b-aid"><i class="bi bi-exclamation-triangle-fill"></i> Needs Aid</span>'}</td>
        <td style="font-family:var(--mono);font-size:11.5px;color:${c.custody>c.maxSent&&c.maxSent>0?'var(--red)':'var(--t2)'}">${c.custody>0?c.custody+'d':'—'}</td>
        <td onclick="event.stopPropagation()">
          <div style="display:flex;gap:4px">
            <button class="btn btn-ghost btn-xs" onclick="openPanel('${c.id}')"><i class="bi bi-eye"></i></button>
            <button class="btn btn-ghost btn-xs" onclick="openOverride('${c.id}')"><i class="bi bi-sliders"></i></button>
          </div>
        </td>
      </tr>`).join('');
  }

  const start = total > 0 ? (pg-1)*pp+1 : 0;
  const end   = Math.min(pg*pp, total);
  const piEl  = $('pag-info');
  if (piEl) piEl.textContent = total > 0 ? `Showing ${start}–${end} of ${total}` : 'No cases';

  let ph = '';
  if (pg>1)     ph += `<div class="pag-btn" onclick="goPage(${pg-1})"><i class="bi bi-chevron-left"></i></div>`;
  for (let i=1; i<=Math.min(pages,7); i++) ph += `<div class="pag-btn ${i===pg?'active':''}" onclick="goPage(${i})">${i}</div>`;
  if (pg<pages) ph += `<div class="pag-btn" onclick="goPage(${pg+1})"><i class="bi bi-chevron-right"></i></div>`;
  const pbEl = $('pag-btns'); if (pbEl) pbEl.innerHTML = ph;
}

function goPage(p) { STATE.table.page = p; renderTable(); }

/* ================================================================
   10. REGISTRY TABLE
   ================================================================ */
function renderRegistry() {
  const q  = ($('cr-search')?.value || '').toLowerCase();
  const st = $('cr-status')?.value  || '';
  let data = [...CASES];
  if (q)  data = data.filter(c => [c.num,c.title,c.court,c.type].some(v => v.toLowerCase().includes(q)));
  if (st) data = data.filter(c => c.status === st);
  data.sort((a,b) => b.priority - a.priority);

  const { page:pg, perPage:pp } = STATE.registry;
  const total = data.length;
  const pages = Math.max(1, Math.ceil(total/pp));
  const slice = data.slice((pg-1)*pp, pg*pp);
  const tbody = $('reg-tbody'); if (!tbody) return;
  const stMap = { Pending:'b-pending', Hearing:'b-hearing', Decided:'b-decided' };

  tbody.innerHTML = slice.map(c => `
    <tr onclick="openPanel('${c.id}')">
      <td><span class="case-num">${esc(c.num)}</span></td>
      <td><div class="case-title-cell" title="${esc(c.title)}">${esc(c.title)}</div></td>
      <td><span class="court-pill">${esc(c.court)}</span></td>
      <td><span class="badge b-type">${esc(c.type)}</span></td>
      <td style="font-family:var(--mono);font-size:11.5px;color:var(--t2)">${fmtDate(c.filed)}</td>
      <td><span class="badge ${stMap[c.status]||'b-type'}">${c.status}</span></td>
      <td><span class="badge b-${c.level}">${c.level}</span></td>
      <td><div style="display:flex;gap:5px;flex-wrap:wrap">${c.entities.slice(0,2).map(e=>`<span class="entity-tag" style="font-size:10px;padding:2px 7px">${esc(e)}</span>`).join('')}</div></td>
      <td><button class="btn btn-ghost btn-xs" onclick="event.stopPropagation();openPanel('${c.id}')"><i class="bi bi-eye"></i></button></td>
    </tr>`).join('');

  const rpEl = $('reg-pag-info'); if (rpEl) rpEl.textContent = `Showing ${(pg-1)*pp+1}–${Math.min(pg*pp,total)} of ${total}`;
  let rph = '';
  for (let i=1;i<=pages;i++) rph += `<div class="pag-btn ${i===pg?'active':''}" onclick="regPage(${i})">${i}</div>`;
  const rbEl = $('reg-pag-btns'); if (rbEl) rbEl.innerHTML = rph;
}
function regPage(p) { STATE.registry.page = p; renderRegistry(); }

/* ================================================================
   11. CASE DETAIL PANEL
   ================================================================ */
function openPanel(id) {
  const c = CASES.find(x => x.id === id); if (!c) return;
  STATE.selectedCase = id;

  const dlHtml = c.deadlines.length
    ? c.deadlines.map(d => `
        <div class="deadline-item">
          <div class="deadline-dot" style="background:${d.color}"></div>
          <div class="deadline-info"><div class="deadline-name">${esc(d.name)}</div><div class="deadline-date">${fmtDate(d.date)}</div></div>
          <div class="deadline-days" style="background:${d.color==='var(--red)'?'var(--red-dim)':'var(--amber-dim)'};color:${d.color}">${d.days===0?'TODAY':d.days+'d'}</div>
        </div>`).join('')
    : '<p style="font-size:12px;color:var(--t2)">No active deadlines.</p>';

  $('panel-content').innerHTML = `
    <div class="panel-close" onclick="closePanel()"><i class="bi bi-x-lg"></i></div>
    <div class="panel-tags">
      <span class="badge b-${c.level}">${c.level}</span>
      <span class="badge b-type">${c.type}</span>
      ${!c.hasLawyer?'<span class="badge b-aid"><i class="bi bi-exclamation-triangle-fill"></i> Needs Legal Aid</span>':''}
      <span class="badge b-type">${c.status}</span>
    </div>
    <div class="panel-title">${esc(c.title)}</div>
    <div class="panel-sub"><span class="mono" style="color:var(--gold-hi)">${esc(c.num)}</span> · ${esc(c.court)} · Filed ${fmtDate(c.filed)}</div>
    ${!c.hasLawyer?`<div class="aid-alert"><div class="aid-alert-title"><i class="bi bi-shield-exclamation"></i> Immediate Legal Aid Required</div><p>This undertrial has no legal representation. Under Article 39A and NALSA guidelines, the Court must suo motu assign counsel before the next date of hearing.</p></div>`:''}

    <div class="panel-sec">
      <div class="panel-sec-label">Case Metrics</div>
      <div class="info-grid">
        <div class="info-box"><div class="info-box-label">Priority Score</div><div class="info-box-val" style="color:${scoreColor(c.priority)};font-family:var(--mono);font-size:22px">${c.priority}<span style="font-size:12px;color:var(--t2)">/100</span></div></div>
        <div class="info-box"><div class="info-box-label">Priority Level</div><div class="info-box-val"><span class="badge b-${c.level}">${c.level}</span></div></div>
        <div class="info-box"><div class="info-box-label">Days in Custody</div><div class="info-box-val" style="color:${c.custody>c.maxSent&&c.maxSent>0?'var(--red)':'var(--t0)'}">${c.custody>0?c.custody+' days':'N/A'}</div></div>
        <div class="info-box"><div class="info-box-label">Max Sentence</div><div class="info-box-val">${c.maxSent>0?c.maxSent+' days':'N/A'}</div></div>
        <div class="info-box"><div class="info-box-label">Legal Section</div><div class="info-box-val" style="font-size:13px">${esc(c.section)}</div></div>
        <div class="info-box"><div class="info-box-label">Legal Aid</div><div class="info-box-val">${c.hasLawyer?'<span style="color:var(--teal)">Represented</span>':'<span style="color:var(--red)">Not Assigned</span>'}</div></div>
      </div>
    </div>

    <div class="panel-sec">
      <div class="panel-sec-label">AI Score Breakdown (Module B)</div>
      <div class="breakdown-item">
        <div class="breakdown-hdr"><span>Urgency Component</span><span>${Math.round(c.priority*.55)}</span></div>
        <div class="breakdown-track"><div class="breakdown-fill" style="width:${c.priority*.55}%;background:var(--red)"></div></div>
      </div>
      <div class="breakdown-item">
        <div class="breakdown-hdr"><span>Importance Component</span><span>${Math.round(c.priority*.30)}</span></div>
        <div class="breakdown-track"><div class="breakdown-fill" style="width:${c.priority*.30}%;background:var(--sky)"></div></div>
      </div>
      <div class="breakdown-item">
        <div class="breakdown-hdr"><span>Undertrial Multiplier</span><span>${c.custody>0?'1.50×':'1.00×'}</span></div>
        <div class="breakdown-track"><div class="breakdown-fill" style="width:${c.custody>0?100:66}%;background:var(--amber)"></div></div>
      </div>
      <div class="breakdown-item">
        <div class="breakdown-hdr"><span>No Legal Aid Bonus</span><span>${!c.hasLawyer?'+15':'0'}</span></div>
        <div class="breakdown-track"><div class="breakdown-fill" style="width:${!c.hasLawyer?15:0}%;background:var(--red);opacity:.5"></div></div>
      </div>
    </div>

    <div class="panel-sec">
      <div class="panel-sec-label">Extracted Entities (Module A)</div>
      <div class="entities-row">${c.entities.map(e=>`<span class="entity-tag">${esc(e)}</span>`).join('')}</div>
    </div>

    <div class="panel-sec">
      <div class="panel-sec-label">AI Legal Summary (Module C)</div>
      <div class="ai-block"><div class="ai-block-hdr"><i class="bi bi-cpu-fill"></i> LegalSummarizer v2.1 · Confidence 94%</div>${esc(c.summary)}</div>
    </div>

    <div class="panel-sec">
      <div class="panel-sec-label">Deadlines & Hearings (Module D)</div>
      ${dlHtml}
    </div>

    <div class="panel-actions">
      <button class="btn btn-primary btn-sm" onclick="openOverride('${c.id}')"><i class="bi bi-sliders2"></i> Override Priority</button>
      <button class="btn btn-ghost btn-sm" onclick="toast('Hearing Scheduled','Date set for ${c.id}','success')"><i class="bi bi-calendar-check"></i> Schedule</button>
      <button class="btn btn-ghost btn-sm" onclick="toast('Exporting','PDF downloading...','info')"><i class="bi bi-filetype-pdf"></i> Export PDF</button>
      <button class="btn btn-teal btn-sm"  onclick="toast('Legal Aid Notice','Notice generated & sent','success')"><i class="bi bi-briefcase"></i> Generate Notice</button>
    </div>`;
  $('panel-overlay').classList.add('open');
}
function closePanel() { $('panel-overlay').classList.remove('open'); }

/* ================================================================
   12. PRIORITY OVERRIDE MODAL
   ================================================================ */
function openOverride(id) {
  const c = CASES.find(x => x.id === id); if (!c) return;
  $('override-content').innerHTML = `
    <div class="modal-title">Override Priority</div>
    <div class="modal-sub"><span class="mono" style="color:var(--gold-hi)">${esc(c.num)}</span> — ${esc(c.title)}</div>
    <div style="margin-bottom:12px;display:flex;justify-content:space-between"><span style="font-size:12px;color:var(--t2)">Current:</span><span class="badge b-${c.level}">${c.level} (${c.priority})</span></div>
    <div class="form-field" style="margin-bottom:14px"><label>New Priority Level</label>
      <select class="form-input" id="ov-level">${PRIORITY_ORDER.map(l=>`<option ${l===c.level?'selected':''}>${l}</option>`).join('')}</select>
    </div>
    <div class="form-field" style="margin-bottom:14px"><label>New Score (0–100)</label>
      <div class="range-wrap"><input type="range" min="0" max="100" value="${c.priority}" id="ov-score" oninput="$('ov-sv').textContent=this.value"><div class="range-val" id="ov-sv">${c.priority}</div></div>
    </div>
    <div class="form-field" style="margin-bottom:14px"><label>Reason for Override</label>
      <textarea class="form-input" rows="3" id="ov-reason" placeholder="Judicial reasoning..."></textarea>
    </div>
    <div class="form-field"><label>Designation</label><input class="form-input" id="ov-desig" value="Justice R. Krishnan, Presiding Judge"></div>
    <div class="modal-actions">
      <button class="btn btn-ghost" onclick="closeModal('override-modal')">Cancel</button>
      <button class="btn btn-primary" onclick="submitOverride('${id}')"><i class="bi bi-check-lg"></i> Confirm Override</button>
    </div>`;
  $('override-modal').classList.add('open');
}
function submitOverride(id) {
  const c     = CASES.find(x => x.id === id);
  const level = $('ov-level').value;
  const score = parseInt($('ov-score').value);
  if (c) { c.level = level; c.priority = score; }
  closeModal('override-modal');
  renderTable();
  toast('Priority Updated', `${id} → ${level} (${score})`, 'success');
  AUDIT_DATA.unshift({ type:'override', title:`Priority Override — ${c?.num||id}`, detail:`Changed to ${level} (${score})`, time:'Just now', user:$('ov-desig')?.value||'User' });
}
function closeModal(id) { $(id)?.classList.remove('open'); }

/* ================================================================
   13. CAUSE LIST
   ================================================================ */
function initCauseList() {
  const el = $('cl-date');
  if (el && !el.value) el.value = new Date().toISOString().split('T')[0];
}

function generateCauseList() {
  loadStart();
  const court = $('cl-court')?.value || '';
  const max   = parseInt($('cl-max')?.value || '50');
  const date  = $('cl-date')?.value  || new Date().toISOString().split('T')[0];
  let data    = [...CASES];
  if (court) data = data.filter(c => c.court === court);
  data.sort((a,b) => b.priority - a.priority);
  data = data.slice(0, max);

  const groups = Object.fromEntries(PRIORITY_ORDER.map(l => [l, []]));
  data.forEach((c,i) => { if (groups[c.level]) groups[c.level].push({...c, rank:i+1}); });

  const gc = {
    IMMEDIATE:{ bg:'rgba(224,82,82,.06)',   border:'rgba(224,82,82,.2)',    text:'var(--red)' },
    CRITICAL: { bg:'rgba(232,129,74,.06)',  border:'rgba(232,129,74,.2)',   text:'var(--orange)' },
    HIGH:     { bg:'rgba(232,184,74,.06)',  border:'rgba(232,184,74,.2)',   text:'var(--amber)' },
    MEDIUM:   { bg:'rgba(74,157,224,.06)',  border:'rgba(74,157,224,.2)',   text:'var(--sky)' },
    LOW:      { bg:'rgba(56,191,164,.06)',  border:'rgba(56,191,164,.2)',   text:'var(--teal)' },
    ROUTINE:  { bg:'rgba(90,106,130,.04)',  border:'rgba(90,106,130,.15)',  text:'var(--t2)' },
  };
  const notes = { IMMEDIATE:'⚠ Immediate hearing required', CRITICAL:'Urgent listing recommended', HIGH:'Priority listing recommended', MEDIUM:'Standard expedited listing', LOW:'Routine listing', ROUTINE:'Deferred listing acceptable' };

  let html = '';
  PRIORITY_ORDER.forEach(level => {
    const items = groups[level]; if (!items.length) return;
    const g = gc[level];
    html += `
      <div class="cl-group">
        <div class="cl-group-hdr" style="background:${g.bg};border-color:${g.border}">
          <div style="width:10px;height:10px;border-radius:50%;background:${g.text};box-shadow:0 0 8px ${g.text};flex-shrink:0"></div>
          <div class="cl-group-title" style="color:${g.text}">${level}</div>
          <div class="cl-group-cnt" style="background:${g.bg};color:${g.text};border:1px solid ${g.border}">${items.length} cases</div>
          <div class="cl-group-note">${notes[level]||''}</div>
        </div>
        <div class="cl-items">
          ${items.map((c,i) => `
            <div class="cl-item" onclick="openPanel('${c.id}')">
              <div class="cl-rank">${String(i+1).padStart(2,'0')}</div>
              <div class="cl-info">
                <div class="cl-num">${esc(c.num)}</div>
                <div class="cl-name">${esc(c.title)}</div>
                <div class="cl-meta">${esc(c.court)} · ${esc(c.type)} · ${esc(c.section)}</div>
              </div>
              <div class="cl-badges">
                ${!c.hasLawyer?'<span class="badge b-aid" style="font-size:10px">No Aid</span>':''}
                ${c.custody>0?`<span class="badge" style="background:var(--amber-dim);color:var(--amber);font-size:10px">${c.custody}d</span>`:''}
                ${c.deadlines.some(d=>d.days<=3)?'<span class="badge" style="background:var(--red-dim);color:var(--red);font-size:10px"><i class="bi bi-clock"></i> Urgent</span>':''}
              </div>
              <div class="cl-score">${c.priority}</div>
            </div>`).join('')}
        </div>
      </div>`;
  });

  const out = $('cl-output');
  if (out) out.innerHTML = `
    <div class="card">
      <div class="card-header">
        <span class="card-title"><i class="bi bi-calendar-week-fill"></i> Cause List — ${fmtDate(date)} · ${court||'All Courts'} · ${data.length} cases</span>
        <div style="display:flex;gap:8px">
          <button class="btn btn-ghost btn-sm" onclick="window.print()"><i class="bi bi-printer"></i> Print</button>
          <button class="btn btn-ghost btn-sm" onclick="toast('Exported','PDF downloaded','success')"><i class="bi bi-filetype-pdf"></i> PDF</button>
          <button class="btn btn-ghost btn-sm" onclick="exportCSV()"><i class="bi bi-filetype-csv"></i> CSV</button>
        </div>
      </div>
      <div class="card-body">${html||'<p style="color:var(--t2);text-align:center;padding:32px">No cases found for selected filters.</p>'}</div>
    </div>`;
  setTimeout(loadDone, 400);
  toast('Cause List Generated', `${data.length} cases · ${court||'All Courts'}`, 'success');
}

/* ================================================================
   14. ANALYTICS
   ================================================================ */
function initAnalytics() {
  setTimeout(() => {
    initAnalyticsCharts();
    renderCourtDist();
  }, 60);
}
function renderCourtDist() {
  const el = $('court-dist'); if (!el) return;
  const data = [
    { name:'Supreme Court',  count:68, color:'var(--gold)' },
    { name:'Delhi HC',        count:54, color:'var(--sky)' },
    { name:'Bombay HC',       count:47, color:'var(--teal)' },
    { name:'Madras HC',       count:40, color:'var(--violet)' },
    { name:'Allahabad HC',    count:38, color:'var(--orange)' },
  ];
  const mx = Math.max(...data.map(d=>d.count));
  el.innerHTML = data.map(d => `
    <div class="court-item">
      <div class="court-hdr"><span>${d.name}</span><span>${d.count}</span></div>
      <div class="court-track"><div class="court-fill" style="width:${(d.count/mx)*100}%;background:${d.color}"></div></div>
    </div>`).join('');
}

/* ================================================================
   15. AUDIT LOG
   ================================================================ */
let _auditFilter = 'all';
function filterAudit(type, el) {
  _auditFilter = type;
  document.querySelectorAll('.af-btn').forEach(b => b.classList.remove('active'));
  el.classList.add('active');
  renderAudit();
}
function renderAudit() {
  const el = $('audit-entries'); if (!el) return;
  const icons = { override:'bi-sliders', view:'bi-eye', export:'bi-download', error:'bi-exclamation-circle', system:'bi-cpu' };
  let data = [...AUDIT_DATA];
  if (_auditFilter !== 'all') data = data.filter(a => a.type === _auditFilter);
  el.innerHTML = data.map(a => `
    <div class="audit-entry">
      <div class="audit-ico t-${a.type}"><i class="bi ${icons[a.type]||'bi-dot'}"></i></div>
      <div class="audit-body"><div class="audit-title">${esc(a.title)}</div><div class="audit-detail">${esc(a.detail)}</div></div>
      <div class="audit-meta"><div class="audit-time">${a.time}</div><div class="audit-user">${esc(a.user)}</div></div>
    </div>`).join('') || '<div style="padding:40px;text-align:center;color:var(--t2)">No entries for this filter.</div>';
}

/* ================================================================
   16. SETTINGS
   ================================================================ */
function switchSettings(tab, el) {
  document.querySelectorAll('.settings-nav-item').forEach(n => n.classList.remove('active'));
  document.querySelectorAll('.settings-sec').forEach(s => s.classList.remove('active'));
  el.classList.add('active');
  $('ss-' + tab)?.classList.add('active');
}

/* ================================================================
   17. COMMAND PALETTE
   ================================================================ */
const CMD = [
  { group:'Navigate', items:[
    { label:'Dashboard',          sub:'Overview & live stats',      icon:'bi-grid-1x2-fill',    key:'G D', action:() => navigate('dashboard',  document.querySelectorAll('.nav-item')[0]) },
    { label:'Case Registry',      sub:'All registered cases',       icon:'bi-folder2-open',     key:'G C', action:() => navigate('cases',      document.querySelectorAll('.nav-item')[1]) },
    { label:'Cause List',         sub:'Generate hearing schedule',  icon:'bi-calendar-week-fill',key:'G L', action:() => navigate('causelist',  document.querySelectorAll('.nav-item')[2]) },
    { label:'Analytics',          sub:'AI model & workload stats',  icon:'bi-bar-chart-line-fill',key:'G A', action:() => navigate('analytics', document.querySelectorAll('.nav-item')[3]) },
    { label:'Audit Log',          sub:'Immutable activity trail',   icon:'bi-shield-check',     key:'G U', action:() => navigate('audit',      document.querySelectorAll('.nav-item')[4]) },
    { label:'Settings',           sub:'Configure system & modules', icon:'bi-gear-fill',        key:'G S', action:() => navigate('settings',   document.querySelectorAll('.nav-item')[5]) },
  ]},
  { group:'Actions', items:[
    { label:'Export CSV',         sub:'Download all cases',         icon:'bi-filetype-csv',     key:'',    action:() => { closePalette(); exportCSV(); } },
    { label:'Generate Cause List',sub:'Build today\'s list',        icon:'bi-lightning-fill',   key:'',    action:() => { closePalette(); navigate('causelist', document.querySelectorAll('.nav-item')[2]); setTimeout(generateCauseList,150); } },
    { label:'Refresh Data',       sub:'Sync backend modules',       icon:'bi-arrow-clockwise',  key:'',    action:() => { closePalette(); toast('Refreshed','All modules synced','success'); } },
  ]},
];
function openPalette() { STATE.cmdOpen = true; $('cmd-overlay')?.classList.add('open'); $('cmd-input')?.focus(); renderPalette(''); }
function closePalette(){ STATE.cmdOpen = false; $('cmd-overlay')?.classList.remove('open'); }
function renderPalette(q) {
  const el = $('cmd-results'); if (!el) return;
  const ql = q.toLowerCase();
  let html = '';
  CMD.forEach(g => {
    const hits = g.items.filter(i => !ql || i.label.toLowerCase().includes(ql) || i.sub.toLowerCase().includes(ql));
    if (!hits.length) return;
    html += `<div class="cmd-group-label">${g.group}</div>`;
    html += hits.map(it => `
      <div class="cmd-item" onclick="(${it.action.toString()})()">
        <div class="cmd-item-ico"><i class="bi ${it.icon}"></i></div>
        <div><div class="cmd-item-label">${esc(it.label)}</div><div class="cmd-item-sub">${esc(it.sub)}</div></div>
        ${it.key?`<div class="cmd-item-key">${it.key}</div>`:''}
      </div>`).join('');
  });
  el.innerHTML = html || `<div style="padding:32px;text-align:center;color:var(--t2)">No results for "${esc(q)}"</div>`;
}

/* ================================================================
   18. CSV EXPORT
   ================================================================ */
function exportCSV() {
  const headers = ['Case Number','Title','Court','Type','Priority Score','Level','Has Lawyer','Custody Days','Status','Section'];
  const rows    = CASES.map(c => [c.num,c.title,c.court,c.type,c.priority,c.level,c.hasLawyer?'Yes':'No',c.custody||0,c.status,c.section]);
  const csv     = [headers,...rows].map(r => r.map(v=>`"${String(v).replace(/"/g,'""')}"`).join(',')).join('\n');
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob([csv],{type:'text/csv'})), download:`legalai_cases_${new Date().toISOString().split('T')[0]}.csv` });
  a.click();
  toast('Export Complete', `${CASES.length} cases exported`, 'success');
}

/* ================================================================
   19. KEYBOARD SHORTCUTS
   ================================================================ */
let _kbuf = '', _ktimer = null;
document.addEventListener('keydown', e => {
  if ((e.metaKey||e.ctrlKey) && e.key==='k') { e.preventDefault(); STATE.cmdOpen ? closePalette() : openPalette(); return; }
  if (e.key==='Escape') {
    if (STATE.cmdOpen) { closePalette(); return; }
    if ($('panel-overlay')?.classList.contains('open')) { closePanel(); return; }
    document.querySelectorAll('.modal-overlay.open').forEach(m => m.classList.remove('open'));
    return;
  }
  if (['INPUT','TEXTAREA','SELECT'].includes(document.activeElement?.tagName)) return;
  _kbuf += e.key.toUpperCase();
  clearTimeout(_ktimer); _ktimer = setTimeout(() => _kbuf='', 800);
  const navs = document.querySelectorAll('.nav-item');
  const map = { 'GD':[0,'dashboard'], 'GC':[1,'cases'], 'GL':[2,'causelist'], 'GA':[3,'analytics'], 'GU':[4,'audit'], 'GS':[5,'settings'] };
  if (map[_kbuf]) { const [i,p]=map[_kbuf]; navigate(p,navs[i]); _kbuf=''; }
  if (_kbuf==='?') { toast('Keyboard Shortcuts','⌘K: Palette · GD/GC/GL/GA/GU/GS: Navigate · Esc: Close','info'); _kbuf=''; }
});

/* ================================================================
   20. GLOBAL EVENT DELEGATION
   ================================================================ */
document.addEventListener('click', e => {
  // Close notif panel on outside click
  if (STATE.notifOpen) {
    const panel = $('notif-panel');
    const btn   = $('notif-btn');
    if (panel && !panel.contains(e.target) && !btn?.contains(e.target)) {
      STATE.notifOpen = false;
      panel.classList.remove('open');
    }
  }
  if (e.target.id === 'cmd-overlay')   closePalette();
  if (e.target.id === 'panel-overlay') closePanel();
});

/* ================================================================
   21. APP INIT
   ================================================================ */
document.addEventListener('DOMContentLoaded', () => {
  startClock();
  initDashboardCharts();
  renderTable();
  renderNotif();

  // Pre-set cause list date
  const cld = $('cl-date');
  if (cld) cld.value = new Date().toISOString().split('T')[0];

  // Top search
  $('top-search')?.addEventListener('input', e => {
    const q = e.target.value.trim(); if (!q) return;
    navigate('dashboard', document.querySelectorAll('.nav-item')[0]);
    const fs = $('f-search'); if (fs) { fs.value = q; applyFilters(); }
  });

  // Command palette input
  $('cmd-input')?.addEventListener('input', e => renderPalette(e.target.value));

  toast('System Online', 'LegalAI v2.0 · All modules loaded', 'success');
});