import { Shell } from './components/Shell';
import { MatchProvider } from './state/match';
import { VideoStage } from './video/VideoStage';

/** 应用入口：普通交互模式渲染工作台外壳；`?video_stage=1` 进入无头视频导出舞台。 */
export default function App() {
  const isVideoStage =
    typeof window !== 'undefined' &&
    new URLSearchParams(window.location.search).get('video_stage') === '1';
  if (isVideoStage) {
    return <VideoStage />;
  }
  return (
    <MatchProvider>
      <Shell />
    </MatchProvider>
  );
}
