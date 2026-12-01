// Watches Streamlit's live theme (the --st-* variables it gives components) so
// a switch in the ⋮ Settings menu, which does not rerun the app, still flips our
// colors at once (data-fc-theme on <html>) and asks Python to redraw the charts.
export default function ({ data, parentElement, setStateValue }) {
  const host = parentElement.host ?? parentElement;
  let sent = data.mode;

  function brightness(color) {
    // A probe must sit in the rendered document: a light-DOM child of the
    // component's shadow host has no computed style and read as "white".
    const probe = document.createElement('span');
    probe.style.color = color;
    probe.style.display = 'none';
    document.body.appendChild(probe);
    const parts = getComputedStyle(probe).color.match(/\d+(\.\d+)?/g);
    probe.remove();
    if (!parts) return null;
    const [r, g, b] = parts.map(Number);
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  }

  function sync() {
    const background = getComputedStyle(host)
      .getPropertyValue('--st-background-color')
      .trim();
    if (!background) return;
    const level = brightness(background);
    if (level === null) return;
    const mode = level < 0.5 ? 'dark' : 'light';
    document.documentElement.dataset.fcTheme = mode;
    if (mode !== sent) {
      sent = mode;
      setStateValue('mode', mode);
    }
  }

  sync();
  const timer = setInterval(sync, 600);
  return () => clearInterval(timer);
}
