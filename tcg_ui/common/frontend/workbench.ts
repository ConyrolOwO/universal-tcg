import type { GameUiPlugin } from '../contracts/session';
import './workbench.css';

/** 由各入口注入插件。游戏间只跳转主页，不传会话、查询串或片段。 */
export function mountWorkbench(plugin: GameUiPlugin, mount: () => void): void {
  const nav = document.createElement('nav');
  nav.className = 'tcg-workbench';
  nav.setAttribute('aria-label', '游戏工作台');
  document.documentElement.style.setProperty('--tcg-nav-h', '36px');
  const home = document.createElement('a');
  home.className = 'tcg-home';
  home.textContent = 'TCG  /  对战室';
  home.href = '/';
  home.title = '返回当前游戏入口';
  const current = document.createElement('b');
  current.textContent = plugin.title;
  current.title = plugin.zones.join(' · ');
  const format = document.createElement('span');
  format.textContent = plugin.format;
  const status = document.createElement('span');
  status.className = 'tcg-link-status';
  status.textContent = '本机';
  status.setAttribute('role', 'status');
  window.addEventListener('tcg:status', ev => {
    const code = (ev as CustomEvent<number>).detail;
    status.textContent = code === 409 ? '版本已变化' : code >= 500 ? '服务异常' : '本机';
  });
  const peer = document.createElement('a');
  peer.href = plugin.peer.url;
  peer.referrerPolicy = 'no-referrer';
  peer.textContent = '切换至' + plugin.peer.title + ' ↗';
  peer.rel = 'noreferrer';
  peer.target = '_blank';
  nav.dataset.game = plugin.id;
  nav.append(home, current, format, status, peer);
  document.body.prepend(nav);
  mount();
}
