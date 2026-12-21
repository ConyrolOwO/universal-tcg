/** 游戏实现保留自己的协议字段。工作台只接受现行版本和授权席位的投影。 */
export interface SessionTransport {
  request(path: string, init?: RequestInit): Promise<Response>;
  events(path: string): EventSource;
}

export interface ChoiceSchema {
  kind: 'Option' | 'Set' | 'Ordered' | 'Allocate';
  min: number;
  max: number;
  options: readonly string[];
  total?: number;
}

export interface SessionProjection {
  revision: number;
  seat: number;
  requestId: number | null;
  choice: ChoiceSchema | null;
}

export interface GameUiPlugin {
  id: string;
  title: string;
  format: string;
  zones: readonly string[];
  transport: SessionTransport;
  peer: { title: string; url: string };
}

/** 禁止把浏览器的席位凭据发送给别的站点或重定向目标。 */
export function createTransport(base = ''): SessionTransport {
  const local = (path: string) => {
    const url = new URL(base + path, window.location.origin);
    if (url.origin !== window.location.origin) throw new Error('会话请求必须同源');
    return url;
  };
  return {
    async request(path, init = {}) {
      const response = await fetch(local(path), {
        ...init, cache: 'no-store', credentials: 'same-origin', redirect: 'error',
      });
      window.dispatchEvent(new CustomEvent('tcg:status', { detail: response.status }));
      return response;
    },
    events: path => new EventSource(local(path)),
  };
}

export function choiceHint(choice: ChoiceSchema): string {
  const count = choice.min === choice.max ? String(choice.min) : choice.min + '–' + choice.max;
  switch (choice.kind) {
    case 'Option': return '选择一项';
    case 'Set': return '选择 ' + count + ' 项';
    case 'Ordered': return '依次选择 ' + count + ' 项';
    case 'Allocate': return '分配 ' + (choice.total ?? choice.max) + ' 点';
  }
}
