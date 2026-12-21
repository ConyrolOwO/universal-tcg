import { useEffect, useRef, useState } from 'react';

import * as api from '../api/client';
import type { Config, JobReceipt, MatchView, VideoExportResult } from '../api/types';
import '../styles/video.css';

export interface ExportVideoDialogProps {
  open: boolean;
  view: MatchView;
  config: Config | null;
  onClose: () => void;
}

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function formatDuration(sec: number): string {
  const total = Math.max(0, Math.round(sec));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return m > 0 ? `${m} 分 ${s.toString().padStart(2, '0')} 秒` : `${s} 秒`;
}

/** 导出对局视频弹窗：配置节奏 / 视角 / 画质 / 倍速，实时显示渲染进度并提供预览与 MP4 下载。 */
export function ExportVideoDialog({ open, view, config, onClose }: ExportVideoDialogProps) {
  const [preset, setPreset] = useState<'smart' | 'full' | 'fast'>('smart');
  const [resolution, setResolution] = useState<'1080p' | '720p'>('1080p');
  const [speed, setSpeed] = useState<number>(1.0);
  const [showSidebar, setShowSidebar] = useState<boolean>(true);
  const [job, setJob] = useState<JobReceipt | null>(null);
  const [error, setError] = useState<string>('');
  const pollRef = useRef<number | null>(null);

  useEffect(() => {
    if (!open) {
      return;
    }
    setError('');
  }, [open, view.viewer_seat]);

  useEffect(() => {
    return () => {
      if (pollRef.current != null) {
        window.clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, []);

  if (!open) {
    return null;
  }

  const cap = config?.video_export;
  const ready = cap?.ready === true;
  const running = job != null && (job.status === 'queued' || job.status === 'running');
  const result: VideoExportResult | undefined = job?.status === 'succeeded' ? job.result : undefined;

  const stopPolling = () => {
    if (pollRef.current != null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  const startExport = async () => {
    stopPolling();
    setError('');
    setJob(null);
    try {
      const receipt = await api.exportVideo(view.match_id, {
        preset,
        perspective: 'seat',
        revision: view.revision,
        viewer_seat: view.viewer_seat,
        resolution,
        speed,
        show_sidebar: showSidebar,
      });
      setJob(receipt);
      pollRef.current = window.setInterval(() => {
        void (async () => {
          try {
            const latest = await api.getJob(receipt.id);
            setJob(latest);
            if (latest.status === 'succeeded' || latest.status === 'failed' || latest.status === 'cancelled') {
              stopPolling();
              if (latest.status === 'failed') {
                setError(latest.error || '视频导出失败');
              }
            }
          } catch (err) {
            stopPolling();
            setError(err instanceof Error ? err.message : String(err));
          }
        })();
      }, 400);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const cancelExport = async () => {
    if (!job) return;
    try {
      await api.cancelJob(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleClose = () => {
    if (running && job) {
      void api.cancelJob(job.id);
    }
    stopPolling();
    onClose();
  };

  const progress = job?.progress;
  const presets = cap?.presets ?? [
    { id: 'smart', name: '智能精简（推荐）', description: '折叠纯让过与中间选目标步骤，突出打牌、移动、交锋与得分' },
    { id: 'full', name: '完整逐步', description: '保留每一步决策帧，适合规则复盘' },
    { id: 'fast', name: '快速总览', description: '更紧凑停留时间，快速回看整局走势' },
  ];

  return (
    <div className="dialog" role="dialog" aria-modal="true" aria-label="导出对局视频">
      <div className="dialog__scrim" onClick={handleClose} />
      <div className="dialog__panel">
        <div className="dialog__head">
          <span className="dialog__title">导出对局视频（MP4）</span>
          <button type="button" className="btn btn--sm" onClick={handleClose}>
            关闭
          </button>
        </div>

        {!ready ? (
          <div className="video-dlg__error">
            当前环境暂不支持视频导出：{cap?.reason || '缺少 Chrome / Edge 或 FFmpeg'}
          </div>
        ) : null}

        <div className="dialog__modes">
          {presets.map((item) => (
            <button
              key={item.id}
              type="button"
              className={'dialog__mode' + (preset === item.id ? ' dialog__mode--on' : '')}
              disabled={running}
              onClick={() => setPreset(item.id as 'smart' | 'full' | 'fast')}
            >
              <span className="dialog__mode-label">{item.name}</span>
              <span className="dialog__mode-hint">{item.description}</span>
            </button>
          ))}
        </div>

        <div className="dialog__body">
          <div className="dialog__row">
            <span>固定导出席 {view.viewer_seat} 的受限视角</span>
          </div>

          <div className="dialog__row">
            <label className="dialog__field">
              <span>输出画质</span>
              <select
                value={resolution}
                disabled={running}
                onChange={(event) => setResolution(event.target.value as '1080p' | '720p')}
              >
                <option value="1080p">1080p 高清 (1920×1080)</option>
                <option value="720p">720p 轻量 (1280×720)</option>
              </select>
            </label>
            <label className="dialog__field">
              <span>节奏倍速</span>
              <select
                value={speed}
                disabled={running}
                onChange={(event) => setSpeed(Number(event.target.value))}
              >
                <option value={0.75}>0.75× 细看慢放</option>
                <option value={1.0}>1.0× 标准节奏</option>
                <option value={1.35}>1.35× 轻快</option>
                <option value={1.8}>1.8× 快速</option>
              </select>
            </label>
          </div>

          <label className="dialog__check" style={{ alignSelf: 'flex-start' }}>
            <input
              type="checkbox"
              checked={showSidebar}
              disabled={running}
              onChange={(event) => setShowSidebar(event.target.checked)}
            />
            <span>右侧展示 AI 胜率走势、焦点卡牌与实时战报</span>
          </label>

          {running ? (
            <div className="video-dlg__progress">
              <div className="video-dlg__status">
                <span>{progress?.message || '正在排队启动视频渲染…'}</span>
                <strong>{progress?.percent ?? 0}%</strong>
              </div>
              <div className="video-dlg__bar">
                <div className="video-dlg__bar-fill" style={{ width: `${progress?.percent ?? 4}%` }} />
              </div>
            </div>
          ) : null}

          {error ? <div className="video-dlg__error">{error}</div> : null}

          {result ? (
            <>
              <video
                className="video-dlg__preview"
                src={result.download_url}
                controls
                preload="metadata"
              />
              <div className="video-dlg__summary">
                <span className="chip">{result.width}×{result.height} · {result.fps}fps</span>
                <span className="chip">时长 {formatDuration(result.duration_sec)}</span>
                <span className="chip">{result.frame_count} 关键帧</span>
                <span className="chip">{formatSize(result.size_bytes)}</span>
                <span className="chip chip--muted">渲染耗时 {(result.elapsed_ms / 1000).toFixed(1)}s</span>
              </div>
            </>
          ) : null}
        </div>

        <div className="dialog__foot">
          {running ? (
            <button type="button" className="btn" onClick={() => void cancelExport()}>
              取消导出
            </button>
          ) : (
            <button type="button" className="btn" onClick={handleClose}>
              关闭
            </button>
          )}
          {result ? (
            <a
              className="btn btn--primary"
              href={`${result.download_url}?download=1`}
              download={result.filename}
              style={{ textDecoration: 'none' }}
            >
              下载 MP4（{result.filename}）
            </a>
          ) : (
            <button
              type="button"
              className="btn btn--primary"
              disabled={!ready || running || view.step === 0}
              onClick={() => void startExport()}
            >
              {running ? '正在导出…' : '开始导出 MP4'}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
