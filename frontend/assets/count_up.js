// Big result number counting up from 0% to the server's value (display only).
// Colors come from the page tokens (--fc-up red = 이익, --fc-down blue = 손실),
// which also follow dark mode. Plays every time the page shows it, and again
// on click / Enter; reduced motion shows the final number at once.
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.count_up-root');
  const value = data.value;
  const side = value >= 0 ? 'up' : 'down';
  const pct = v => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(2)}%`;
  root.innerHTML = `
    <style>
      .num {font-size:${data.big ? '3rem' : '2.6rem'};font-weight:800;line-height:1.15;
        font-variant-numeric:tabular-nums;font-family:inherit;cursor:pointer;display:inline-block}
      .num:focus-visible {outline:2px solid var(--fc-accent,#2f6fed);outline-offset:3px;border-radius:6px}
      .up {color:var(--fc-up,#e0383e)} .down {color:var(--fc-down,#2f6fed)}
    </style>
    <div class="num ${side}" role="button" tabindex="0"
         title="누르면 다시 올라가요" aria-label="${pct(value)}, 누르면 다시 재생">${pct(value)}</div>`;
  const num = root.querySelector('.num');
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  let frame;
  const play = () => {
    cancelAnimationFrame(frame);
    if (reduce.matches) { num.textContent = pct(value); return; }
    let start;
    const tick = now => {
      if (start === undefined) start = now;
      const t = Math.min(1, (now - start) / 1200);
      const eased = 1 - Math.pow(1 - t, 3);  // fast first, gentle landing
      num.textContent = pct(value * eased);
      if (t < 1) frame = requestAnimationFrame(tick); else num.textContent = pct(value);
    };
    frame = requestAnimationFrame(tick);
  };
  num.onclick = play;
  num.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); play(); } };
  play();
  return () => cancelAnimationFrame(frame);
}
