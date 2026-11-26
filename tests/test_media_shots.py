import cv2
import pytest

from dscribe_ad import media
from dscribe_ad.contracts import Shot
from dscribe_ad.shots import as_shots, group_scenes, shots_and_scenes


def test_probe(video_6s):
    info = media.probe(video_6s)
    assert info.duration == pytest.approx(6.0, abs=0.2) and (info.width, info.height) == (160, 90)


def test_frames_and_grid(video_6s, tmp_path):
    frames = media.extract_frames(video_6s, [1.0, 3.0, 5.0], max_side=80)
    assert len(frames) == 3 and max(frames[0].shape[:2]) == 80
    # the frames come from differently coloured shots (BGR: shot 1 is red, shot 2 dark green)
    assert frames[0].mean(axis=(0, 1)).argmax() == 2 and frames[1].mean(axis=(0, 1)).argmax() == 1
    grid = media.make_grid(frames, tmp_path / "g" / "s0001.jpg")
    img = cv2.imread(str(grid))
    assert img.shape[:2] == (135, 80)        # three 80x45 tiles stacked: the most square layout


def test_frame_times_see_every_shot():
    shots = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]
    times = media.frame_times((1.0, 5.0), shots, 3)
    assert len(times) == 3 and [int(t // 2) for t in times] == [0, 1, 2]
    assert media.frame_times((1.0, 5.0), shots, 1) == [4.5]          # newest shot first when frames are scarce


def test_detects_hard_cuts(video_6s):
    shots, scenes = shots_and_scenes(video_6s, 6.0)
    assert [round(s.start) for s in shots] == [0, 2, 4]
    assert scenes and scenes[0].shot_ids[0] == 1


def test_no_cut_is_one_shot():
    assert as_shots([], 7.5) == [Shot(id=1, start=0.0, end=7.5)]


def test_scenes_are_runs_of_whole_shots():
    shots = [Shot(id=k, start=a, end=b) for k, (a, b) in enumerate([(0, 3), (3, 5), (5, 9), (9, 12)], 1)]
    scenes = group_scenes(shots, [5.2])                               # coarse cut near the start of shot 3
    assert [(s.start, s.end, s.shot_ids) for s in scenes] == [(0, 5, [1, 2]), (5, 12, [3, 4])]
    assert len(group_scenes(shots, [7.0])) == 1                       # too far from any shot start: ignored
    # a scene lasts at least min_scene_sec: the cut at 5 s comes only 5 s after the first scene began
    assert len(group_scenes(shots, [5.2, 9.1], min_scene_sec=8.0)) == 2
    assert [s.shot_ids for s in group_scenes(shots, [5.2, 9.1], min_scene_sec=8.0)] == [[1, 2, 3], [4]]
