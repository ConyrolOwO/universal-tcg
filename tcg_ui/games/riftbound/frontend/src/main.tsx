import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import App from './App';
import { mountWorkbench } from '../../../../common/frontend/workbench';
import { transport } from './api/client';
import './styles/tokens.css';
import './styles/table.css';
import './styles/zones.css';

const container = document.getElementById('root');
if (!container) {
  throw new Error('缺少 #root 挂载点');
}

const mount = () => createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

if (new URLSearchParams(location.search).get('video_stage') === '1') {
  mount();
} else {
  mountWorkbench({
    id: 'riftbound',
    title: '符文战场',
    format: '标准构筑 · V136',
    zones: ['基地', '战场', '符文区', '连锁'],
    transport,
    peer: { title: '宝可梦', url: 'http://127.0.0.1:8783' },
  }, mount);
}
