"""复盘视频只允许授权席位，缺少外部依赖时其他操作保持可用"""

import subprocess
from dataclasses import replace

import pytest

from ..backend.service import PermissionDenied
from ..backend.video import VideoExportOptions, _encode_concat_mp4, _output_frames, video_export_capability
from .test_api import _action, _restricted, _seat, _server, _start


def test_missing_video_tools_only_disable_video(tmp_path, monkeypatch):
    """缺少工具时明确提示，同时对局仍能正常行动"""
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_BROWSER", str(tmp_path / "missing-browser"))
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_FFMPEG", str(tmp_path / "missing-encoder"))
    with _server(tmp_path, monkeypatch) as (service, client):
        cap = client.fetch("/config")["video_export"]
        assert not cap["ready"] and "FFmpeg" in cap["reason"] and "Chrome" in cap["reason"]
        assert video_export_capability(replace(service._cfg, browser_path=None))["ready"] is False
        path, initial = _start(client)
        blocked = client.fetch(path + "/actions", _action(initial))
        view = client.fetch(path + "/handoff", {"seat": 1, "revision": blocked["revision"]})
        options = {
            "revision": view["revision"],
            "viewer_seat": 1,
            "perspective": "seat",
        }
        client.fetch(path + "/video", {**options, "viewer_seat": 0}, status=403)
        client.fetch(path + "/video", {**options, "perspective": "god"}, status=403)
        client.fetch(path + "/video", options, status=503)
        assert client.fetch(path) == view


def test_video_storyboard_inherits_authorized_seat(tmp_path, monkeypatch):
    """复演并核对每帧与素材元数据中的隐私边界"""
    with _server(tmp_path, monkeypatch) as (service, client):
        path, initial = _start(client)
        blocked = client.fetch(path + "/actions", _action(initial))
        mid = initial["match_id"]
        options = VideoExportOptions(preset="full", viewer_seat=1)
        with pytest.raises(PermissionDenied):
            service.build_video_storyboard(mid, options)
        client.fetch(path + "/handoff", {"seat": 1, "revision": blocked["revision"]})
        with pytest.raises(PermissionDenied):
            service.build_video_storyboard(mid, replace(options, viewer_seat=0))
        with pytest.raises(PermissionDenied):
            service.build_video_storyboard(mid, replace(options, perspective="god"))
        story = service.build_video_storyboard(mid, options)
        _restricted(story)
        assert story["meta"]["deck_names"][0] == "未公开"
        assert len(story["frames"]) >= 2 and story["total_duration_ms"] > 0
        for frame in story["frames"]:
            _seat({**frame["view"], "handoff_seat": None}, 1)
            assert not frame["view"]["ballot"]


def test_output_frame_limit_matches_storyboard(tmp_path, monkeypatch):
    """只对总时长取整，末尾重复图片不参与时长计算"""
    durations = [263, 313, 409, 1600]
    assert _output_frames(durations, 30) == 78
    assert _output_frames([10, 10], 25) == 2
    with pytest.raises(ValueError):
        _output_frames([], 30)
    calls = []

    class Encoder:
        returncode = 0

        def poll(self):
            return self.returncode

        def communicate(self):
            return b"", b""

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **_: calls.append(cmd) or Encoder())
    _encode_concat_mp4(tmp_path / "ffmpeg", tmp_path, durations, tmp_path / "test.mp4", 30)
    (command,) = calls
    assert command[command.index("-frames:v") + 1] == "78"
    assert command[command.index("-vf") + 1].startswith("fps=30:")
    assert (tmp_path / "frames.txt").read_text().count("duration ") == len(durations)
