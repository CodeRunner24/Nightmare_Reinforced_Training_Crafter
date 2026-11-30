"""Scoped keyboard defaults; React forwards the accepted keys to Python state."""
from reflex.components.el.elements.typography import Div
from reflex.event import EventHandler, key_event


class KeyboardSurface(Div):
    on_key_down: EventHandler[key_event]


SCRIPT = r"""(() => {
  if (window.__nightmareKeyboardInstalled) return;
  window.__nightmareKeyboardInstalled = true;
  const accepted = new Set(['arrowup','arrowdown','arrowleft','arrowright',
    'w','a','s','d',' ','e','q','.','r','escape','1','2','3','4','5','6','7','8','9','0']);
  let previousRepeat = 0;
  document.addEventListener('keydown', (event) => {
    const game = document.getElementById('crafter-keyboard-surface');
    if (!game || document.activeElement !== game) return;
    if (event.altKey || event.ctrlKey || event.metaKey || event.isComposing) return;
    if (!accepted.has(event.key.toLowerCase())) return;
    event.preventDefault();
    if (event.key === 'Escape') { game.blur(); return; }
    const now = performance.now();
    if (event.repeat && now - previousRepeat < 120) {
      event.stopImmediatePropagation();
      return;
    }
    previousRepeat = now;
  }, true);
  window.addEventListener('blur', () => {
    const game = document.getElementById('crafter-keyboard-surface');
    if (game && document.activeElement === game) game.blur();
  });
})();
"""
