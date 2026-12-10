const $ = (selector) => document.querySelector(selector);
const form = $('#applicant-form');
const personaSelect = $('#persona');
const resultSection = $('#results');
const message = $('#assessment-message');
const api = async (url, options = {}) => {
  const response = await fetch(url, {headers: {'Content-Type': 'application/json'}, ...options});
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
};
const money = (amount) => new Intl.NumberFormat('en-IN', {style:'currency', currency:'INR', maximumFractionDigits:0}).format(amount || 0);
const pretty = (value) => String(value ?? '').replaceAll('_',' ').replace(/\b\w/g, c => c.toUpperCase());
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function showMessage(text, type='info') { message.textContent=text; message.className=`message ${type}`; }
function hideMessage() { message.className='message hidden'; }
function setField(name, value) { const input=form.elements.namedItem(name); if(input && value !== undefined) input.value=value; }
function readApplicant() {
  const data = Object.fromEntries(new FormData(form).entries());
  for (const name of ['monthly_income','monthly_debt','age','employment_months','credit_score','credit_utilisation_pct','loan_amount','loan_tenure_months']) data[name]=Number(data[name]);
  return data;
}
function setLoading(button, loading, text) { button.disabled=loading; button.dataset.label ||= button.innerHTML; button.innerHTML=loading ? text : button.dataset.label; }

form.elements.credit_score.addEventListener('input', e => $('#score-value').textContent=e.target.value);
form.elements.credit_utilisation_pct.addEventListener('input', e => $('#util-value').textContent=`${e.target.value}%`);
function updateAffordability() {
  const income=Number(form.elements.monthly_income.value)||0, debt=Number(form.elements.monthly_debt.value)||0;
  const ratio=income ? debt/income*100 : 0;
  $('#dti-value').textContent=`${ratio.toFixed(0)}%`;
  $('#dti-fill').style.width=`${Math.min(ratio,100)}%`;
  $('#dti-fill').className=ratio>=45?'high':ratio>=30?'medium':'';
  $('#affordability-note').textContent=!income?'Enter a monthly income to calculate this snapshot.':ratio>=45?'High existing debt relative to income; review affordability carefully.':ratio>=30?'Moderate debt load; consider it alongside the full profile.':'Lower existing debt burden based on the values entered.';
}
['monthly_income','monthly_debt'].forEach(name=>form.elements[name].addEventListener('input',updateAffordability));
updateAffordability();
personaSelect.addEventListener('change', async () => {
  if (!personaSelect.value) return;
  try { const all=await api('/api/sample-applicants'); const applicant=all[personaSelect.value]?.data; if(!applicant) return;
    Object.entries(applicant).forEach(([key,value])=>setField(key,value));
    $('#score-value').textContent=applicant.credit_score; $('#util-value').textContent=`${applicant.credit_utilisation_pct}%`;
    updateAffordability(); hideMessage();
  } catch(error) { showMessage(error.message,'error'); }
});
form.addEventListener('submit', async event => {
  event.preventDefault(); hideMessage(); resultSection.className='hidden';
  const button=$('#evaluate-button'); setLoading(button,true,'Assessing…');
  try { const result=await api('/api/evaluate',{method:'POST',body:JSON.stringify({applicant:readApplicant(),selected_model:$('#selected-model').value})}); renderAssessment(result); resultSection.className=''; resultSection.scrollIntoView({behavior:'smooth',block:'start'}); }
  catch(error) { showMessage(error.message,'error'); }
  finally { setLoading(button,false); }
});

function factorRows(items, positive) {
  if(!items?.length) return '<p class="muted">No significant factors found.</p>';
  return items.map(item=>`<div class="factor-row"><span>${esc(item.feature_label)} <span class="muted">(${esc(item.feature_value)})</span></span><b>${Number(item.shap_value)>0?'+':''}${Number(item.shap_value).toFixed(4)}</b></div>`).join('');
}
function renderAssessment(result) {
  const verdict=result.final_verdict||{}; const steps=result.agent_steps||[];
  const isHalted=result.orchestrator_status==='HALTED_BY_DATA_AGENT';
  const risk=verdict.risk_category||'Review'; const riskClass=/low/i.test(risk)?'risk-low':/medium/i.test(risk)?'risk-medium':'risk-high';
  let html=`<div class="result-heading"><div><p class="eyebrow">ASSESSMENT RESULT · ${esc(verdict.application_id||result.application_id||'')}</p><h2>Evaluation report</h2></div><span class="risk-badge ${riskClass}">${esc(risk)} risk</span></div>`;
  html+=`<div class="panel result-panel"><div class="steps">${steps.map(step=>`<div class="step"><strong><span class="${step.status==='SUCCESS'?'ok':'bad'}">${step.status==='SUCCESS'?'✓':'!'}</span> ${esc(step.agent)}</strong><small>${esc(step.summary)}<br>${Number(step.duration_ms||0).toFixed(0)} ms</small></div>`).join('')}</div></div>`;
  if(isHalted) {
    html+=`<div class="panel result-panel"><div class="anomaly"><strong>Application stopped during data validation</strong><p>${esc(verdict.executive_summary)}</p>${(verdict.anomalies||[]).map(item=>`<p><b>${esc(pretty(item.field))}:</b> ${esc(item.message)}</p>`).join('')}</div></div>`;
  } else {
    const pd=Number(verdict.probability_of_default||0), pdPct=Number(verdict.probability_of_default_pct ?? pd*100), dti=Number(readApplicant().monthly_debt)/Math.max(Number(readApplicant().monthly_income),1)*100;
    html+=`<div class="metric-cards"><div class="stat-card"><small>Probability of default</small><strong>${pd.toFixed(4)}</strong><div class="muted">${pdPct.toFixed(1)}% estimated risk</div><div class="bar-track"><div class="bar-fill" style="width:${Math.max(0,Math.min(100,pdPct))}%"></div></div></div><div class="stat-card"><small>Recommendation</small><strong class="recommendation">${esc(verdict.recommendation)}</strong></div><div class="stat-card"><small>Risk category</small><strong><span class="risk-badge ${riskClass}">${esc(risk)}</span></strong></div><div class="stat-card"><small>Debt-to-income ratio</small><strong>${dti.toFixed(1)}<span class="unit">%</span></strong></div></div>`;
    html+=`<div class="panel result-panel"><p class="eyebrow">LOAN OFFICER SUMMARY</p><p class="summary-copy">${esc(verdict.executive_summary)}</p></div>`;
    const safeguards=verdict.safeguards_checklist||[];
    if(safeguards.length) html+=`<div class="panel result-panel"><h3>Safeguards checklist</h3>${safeguards.map((s,i)=>`<label class="safeguard"><input type="checkbox"> <span>${i+1}. ${esc(s)}</span></label>`).join('')}</div>`;
    const drivers=verdict.key_drivers||{};
    html+=`<div class="result-columns"><div class="panel result-panel"><h3>Factors increasing risk</h3>${factorRows(drivers.factors_increasing_risk)}</div><div class="panel result-panel"><h3>Factors reducing risk</h3>${factorRows(drivers.factors_reducing_risk)}</div></div>`;
  }
  html+=`<details class="panel result-panel raw-details"><summary>View complete audit trail</summary><pre>${esc(JSON.stringify(result,null,2))}</pre></details>`;
  resultSection.innerHTML=html;
}

async function init(){try{await api('/health');$('#service-status').textContent='Assessment service ready';$('.live-dot').classList.add('ready');}catch{$('#service-status').textContent='Assessment service unavailable';$('.live-dot').classList.add('offline');}}
init();
