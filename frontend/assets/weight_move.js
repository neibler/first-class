// "비중 이동": each changed asset's bar grows or shrinks from its weight before
// the rebalance to its weight after it. Uses the table's own rounded numbers
// (Python passes them), so the picture never disagrees with the table.
// Korean convention: red = 늘림, blue = 줄임. Plays once per session per date.
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.weight_move-root');
  const rows = data.rows;
  const top = Math.max(1, ...rows.flatMap(r => [r.before, r.after]));
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  root.innerHTML = `
    <style>
      .wm {font-size:${data.big ? '15px' : '13px'};color:var(--fc-ink,#1b2a41);font-family:inherit}
      .head {display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;
        color:var(--fc-muted,#5d6d84)}
      .row {display:grid;grid-template-columns:minmax(7.5em,34%) 1fr 7.2em;align-items:center;gap:10px;
        padding:5px 0}
      .name {overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
      .track {position:relative;height:14px;border-radius:7px;background:var(--fc-skeleton,#e8edf5)}
      .bar {position:absolute;left:0;top:0;bottom:0;border-radius:7px;width:0;
        transition:width 1.1s cubic-bezier(.2,.8,.2,1)}
      .was {position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--fc-muted,#5d6d84);opacity:.55}
      .up .bar {background:var(--fc-up,#e0383e)} .down .bar {background:var(--fc-down,#2f6fed)}
      .nums {text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
      .delta {font-weight:700;margin-left:4px}
      .up .delta {color:var(--fc-up,#e0383e)} .down .delta {color:var(--fc-down,#2f6fed)}
      button {background:var(--fc-card,#fff);color:var(--fc-accent,#2f6fed);
        border:1px solid var(--fc-line,#dbe3ee);border-radius:8px;padding:4px 10px;font:inherit;cursor:pointer}
      button:hover {border-color:var(--fc-accent,#2f6fed)}
      @media (prefers-reduced-motion: reduce) {.bar {transition:none}}
    </style>
    <div class="wm">
      <div class="head"><span>막대: 조정 전 → 조정 후 비중 · 세로선은 조정 전 위치</span>
        <button type="button">↻ 다시 보기</button></div>
      ${rows.map(r => `
        <div class="row ${r.after >= r.before ? 'up' : 'down'}"
             aria-label="${esc(r.label)} ${r.before}%에서 ${r.after}%로">
          <span class="name">${esc(r.label)}</span>
          <span class="track"><span class="bar" data-before="${r.before}" data-after="${r.after}"></span>
            <span class="was" style="left:calc(${(r.before / top) * 100}% - 1px)"></span></span>
          <span class="nums">${r.before}→${r.after}%<span class="delta">${r.after - r.before > 0 ? '+' : ''}${r.after - r.before}</span></span>
        </div>`).join('')}
    </div>`;
  const bars = [...root.querySelectorAll('.bar')];
  const width = (bar, which) => `${(Number(bar.dataset[which]) / top) * 100}%`;
  let frame;
  const play = () => {
    cancelAnimationFrame(frame);
    bars.forEach(bar => { bar.style.transition = 'none'; bar.style.width = width(bar, 'before'); });
    // Two frames: the browser must paint the "before" width before it can
    // animate to "after".
    frame = requestAnimationFrame(() => {
      frame = requestAnimationFrame(() => {
        bars.forEach(bar => { bar.style.transition = ''; bar.style.width = width(bar, 'after'); });
      });
    });
  };
  const finish = () => bars.forEach(bar => { bar.style.transition = 'none'; bar.style.width = width(bar, 'after'); });
  root.querySelector('button').onclick = play;
  const key = `fc-anim:weights:${data.id}`;
  let seen = false;
  try { seen = sessionStorage.getItem(key) === '1'; sessionStorage.setItem(key, '1'); } catch (e) {}
  if (seen || window.matchMedia('(prefers-reduced-motion: reduce)').matches) finish(); else play();
  return () => cancelAnimationFrame(frame);
}
