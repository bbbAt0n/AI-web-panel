/**
 * Open WebUI Dynamic Script Loader (Лабораторная работа 1)
 * Подключает шрифты и применяет акцентные CSS-переменные.
 */

(function () {
  'use strict';

  function injectFonts() {
    if (document.getElementById('openwebui-panel-fonts')) return;

    const preconnect1 = document.createElement('link');
    preconnect1.rel = 'preconnect';
    preconnect1.href = 'https://fonts.googleapis.com';
    document.head.appendChild(preconnect1);

    const preconnect2 = document.createElement('link');
    preconnect2.rel = 'preconnect';
    preconnect2.href = 'https://fonts.gstatic.com';
    preconnect2.crossOrigin = 'anonymous';
    document.head.appendChild(preconnect2);

    const fontLink = document.createElement('link');
    fontLink.id = 'openwebui-panel-fonts';
    fontLink.rel = 'stylesheet';
    fontLink.href =
      'https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap';
    document.head.appendChild(fontLink);
  }

  function applyAccentVariables() {
    const root = document.documentElement;
    root.style.setProperty('--brand-accent', '#10b981');
    root.style.setProperty('--brand-accent-hover', '#059669');
    root.style.setProperty('--brand-accent-light', 'rgba(16, 185, 129, 0.12)');
    root.style.setProperty('--brand-accent-glow', '0 0 16px rgba(16, 185, 129, 0.25)');
    root.style.setProperty('--brand-accent-ring', '0 0 0 2px rgba(16, 185, 129, 0.4)');
  }

  function observeMessages() {
    const observer = new MutationObserver((mutations) => {
      for (const mutation of mutations) {
        for (const node of mutation.addedNodes) {
          if (node.nodeType === Node.ELEMENT_NODE) {
            if (
              node.classList?.contains('message') ||
              node.classList?.contains('user-message') ||
              node.hasAttribute?.('data-message-id')
            ) {
              node.style.animation = 'panelMessageSlide 0.28s cubic-bezier(0.16, 1, 0.3, 1) forwards';
            }
          }
        }
      }
    });

    observer.observe(document.body, {
      childList: true,
      subtree: true,
    });
  }

  function init() {
    injectFonts();
    applyAccentVariables();
    observeMessages();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
