from pathlib import Path

from mleague_haihu_creator.domain import VideoSource
from mleague_haihu_creator.snapshot_pipeline import (
    build_run_id,
    run_snapshot_pipeline,
)


def _source(path: Path) -> VideoSource:
    return VideoSource(
        path=path,
        sha256="a" * 64,
        size_bytes=10,
        duration_seconds=100.0,
        width=1920,
        height=1080,
        frame_rate=30.0,
        frame_rate_raw="30/1",
        time_base="1/90000",
        codec_name="h264",
        format_name="mov,mp4,m4a,3gp,3g2,mj2",
    )


def test_build_run_id_is_stable_and_includes_sampling_config() -> None:
    assert build_run_id(40.0, 100.0, 8.0) == "run_40p000_100p000_fps8"
    assert build_run_id(40.0, 100.0, 30.0) != build_run_id(40.0, 100.0, 8.0)


def test_run_snapshot_pipeline_writes_time_named_images_and_ledger(
    tmp_path: Path, monkeypatch
) -> None:
    video = tmp_path / "game.mp4"
    video.write_bytes(b"video")
    monkeypatch.setattr(
        "mleague_haihu_creator.snapshot_pipeline.probe_video",
        lambda *_args, **_kwargs: _source(video),
    )

    def fake_ffmpeg(command: list[str], *, check: bool) -> None:
        output = Path(command[-1])
        output.parent.mkdir(parents=True, exist_ok=True)
        for index in range(3):
            (output.parent / f"frame_{index + 1:08d}.jpg").write_bytes(b"jpg")

    monkeypatch.setattr("subprocess.run", fake_ffmpeg)
    run = run_snapshot_pipeline(
        video,
        tmp_path / "bucket",
        start_seconds=40.0,
        end_seconds=40.25,
        fps=8.0,
        round_id="1z1-0",
    )

    assert run.run_id == "run_40p000_40p250_fps8"
    assert len(list(run.image_dir.glob("t_*.jpg"))) == 3
    text = run.ledger_path.read_text(encoding="utf-8-sig")
    assert "snapshot_id,round_id,honba,scene_type,video_time,image_path" in text
    assert "1z1-0" in text
    assert "t_000040.000.jpg" in text
