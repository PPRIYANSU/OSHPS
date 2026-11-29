/* OSHPS front-end behaviour: navigation, form validation, prediction requests, history actions. */
(function () {
  'use strict';
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function toast(message) {
    const el = document.createElement('div');
    el.className = 'toast'; el.setAttribute('role', 'status'); el.textContent = message;
    document.body.appendChild(el);
    setTimeout(() => el.remove(), 3500);
  }

  // ---- responsive navigation ----
  const toggle = $('#nav-toggle'), nav = $('#site-nav');
  if (toggle && nav) {
    toggle.addEventListener('click', () => {
      const open = nav.classList.toggle('open');
      toggle.setAttribute('aria-expanded', String(open));
    });
  }

  // ---- prediction form ----
  const form = $('#predict-form');
  if (form) {
    const moduleKey = form.dataset.module;
    const banner = $('#form-error');

    const fmt = (n) => String(Number(n));
    function validateField(el) {
      const label = el.dataset.label, kind = el.dataset.kind, raw = el.value.trim();
      if (raw === '') return `${label} is required.`;
      if (kind === 'choice') return '';
      const num = Number(raw);
      if (!Number.isFinite(num)) return `${label} must be a number.`;
      if (kind === 'int' && !Number.isInteger(num)) return `${label} must be a whole number.`;
      const min = Number(el.dataset.min), max = Number(el.dataset.max);
      if (num < min || num > max) {
        const unit = el.dataset.unit ? ` ${el.dataset.unit}` : '';
        return `${label} must be between ${fmt(min)} and ${fmt(max)}${unit}.`;
      }
      return '';
    }
    function showFieldError(wrapper, message) {
      wrapper.classList.toggle('invalid', Boolean(message));
      $('.error', wrapper).textContent = message || '';
      const input = $('input, select', wrapper);
      input.setAttribute('aria-invalid', message ? 'true' : 'false');
    }
    function showBanner(title, text) {
      $('#form-error-title').textContent = title;
      $('#form-error-text').textContent = text || '';
      banner.hidden = false;
      banner.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
    function setLoading(on) {
      const btn = $('#submit-btn');
      btn.disabled = on; btn.classList.toggle('is-loading', on);
      $('.btn-text', btn).textContent = on ? 'Estimating…' : 'Get estimate';
    }

    // live feedback once a field has been touched
    $$('.field input, .field select', form).forEach((el) => {
      el.addEventListener('blur', () => showFieldError(el.closest('.field'), validateField(el)));
      el.addEventListener('input', () => { if (el.closest('.field').classList.contains('invalid')) showFieldError(el.closest('.field'), validateField(el)); });
    });

    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      banner.hidden = true;
      let firstBad = null;
      $$('.field', form).forEach((wrapper) => {
        const el = $('input, select', wrapper), msg = validateField(el);
        showFieldError(wrapper, msg);
        if (msg && !firstBad) firstBad = el;
      });
      if (firstBad) { firstBad.focus(); showBanner('Please correct the highlighted fields.', ''); return; }

      const payload = {};
      $$('input, select', form).forEach((el) => { payload[el.name] = el.value.trim(); });
      setLoading(true);
      try {
        const response = await fetch(`/api/predict/${moduleKey}`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
        });
        const data = await response.json().catch(() => ({}));
        if (response.status === 201 && data.redirect) { window.location.assign(data.redirect); return; }
        if (response.status === 422 && data.fields) {
          Object.entries(data.fields).forEach(([name, msg]) => {
            const wrapper = $(`.field[data-field="${name}"]`, form);
            if (wrapper) showFieldError(wrapper, msg);
          });
          showBanner('Please correct the highlighted fields.', '');
        } else {
          showBanner('The estimate could not be produced.', data.message || 'Unexpected server response.');
        }
      } catch (err) {
        showBanner('Could not reach the server.', 'Check that the application is still running, then try again.');
      } finally {
        setLoading(false);
      }
    });

    form.addEventListener('reset', () => {
      banner.hidden = true;
      $$('.field', form).forEach((w) => showFieldError(w, ''));
    });

    // demonstration inputs
    $$('[data-sample]').forEach((btn) => btn.addEventListener('click', () => {
      const values = JSON.parse(btn.dataset.sample);
      Object.entries(values).forEach(([name, value]) => {
        const el = form.elements[name]; if (el) el.value = value;
      });
      $$('.field', form).forEach((w) => showFieldError(w, ''));
      banner.hidden = true;
      toast(`${btn.textContent} loaded. Review the values, then choose Get estimate.`);
    }));
  }

  // ---- history actions ----
  async function deleteRecord(id) {
    const response = await fetch(`/api/history/${id}`, { method: 'DELETE' });
    return response.ok;
  }
  $$('[data-delete]').forEach((btn) => btn.addEventListener('click', async () => {
    if (!window.confirm('Delete this assessment? This cannot be undone.')) return;
    try {
      if (!(await deleteRecord(btn.dataset.delete))) throw new Error('not deleted');
      btn.closest('tr').remove();
      if ($$('#history-table tbody tr').length === 0) {
        $('#history-table').closest('.table-wrap').remove();
        $('#history-empty').hidden = false;
        const clear = $('#clear-history'); if (clear) clear.remove();
      }
      toast('Assessment deleted.');
    } catch (e) { toast('Could not delete the assessment. Please try again.'); }
  }));
  const clearBtn = $('#clear-history');
  if (clearBtn) clearBtn.addEventListener('click', async () => {
    if (!window.confirm('Delete ALL saved assessments? This cannot be undone.')) return;
    try {
      const r = await fetch('/api/history', { method: 'DELETE' });
      if (!r.ok) throw new Error('failed');
      window.location.reload();
    } catch (e) { toast('Could not clear the history. Please try again.'); }
  });
  const delResult = $('#delete-result');
  if (delResult) delResult.addEventListener('click', async () => {
    if (!window.confirm('Delete this assessment? This cannot be undone.')) return;
    try {
      if (!(await deleteRecord(delResult.dataset.id))) throw new Error('not deleted');
      window.location.assign('/history');
    } catch (e) { toast('Could not delete the assessment. Please try again.'); }
  });
})();
