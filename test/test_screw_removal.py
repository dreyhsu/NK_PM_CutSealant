import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from cutsealant.config import ConfigManager


def case_with_screws(defect='none', scale=1):
    mask = np.zeros((200, 120), np.uint8)
    points = [[20, 20], [99, 20], [99, 179], [20, 179]]
    if defect == 'notch':
        points = [[20, 20], [99, 20], [99, 70], [70, 100],
                  [99, 130], [99, 179], [20, 179]]
    cv2.polylines(mask, [np.array(points, np.int32)], True, 255, 2)
    for x, y in [(9, 9), (110, 9), (9, 190), (110, 190)]:
        cv2.circle(mask, (x, y), 7, 255, cv2.FILLED)
    # An attached screw used to add a concave branch to the sealant contour.
    cv2.line(mask, (105, 184), (99, 179), 255, 1)
    if defect == 'gap':
        mask[85:115, 96:103] = 0
    # A bright circular feature inside the case must be retained.
    cv2.circle(mask, (60, 50), 6, 255, cv2.FILLED)
    image = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    image[95:105, 55:65] = 100  # Third lightness level for real K-means.
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


@pytest.mark.parametrize('scale', [.5, 1, 2])
def test_removes_attached_corner_disks_without_editing_original_or_inner_circle(processor, scale):
    image = case_with_screws(scale=scale)
    original = image.copy()
    cv2.setRNGSeed(42)
    before = processor.inspection.analyze_crop(image)
    if scale == 1:
        assert not processor._loop_closed_identify(before.contour)
        assert before.result == 'Pass'  # The intact inner edge ignores the screw branch.
    processor.detection_config['screw_removal_enabled'] = True
    cv2.setRNGSeed(42)
    after = processor.inspection.analyze_crop(image)
    assert after.result == 'Pass'
    assert len(after.screw_circles) == 4
    assert np.array_equal(after.raw_mask, before.mask)
    allowed = np.zeros(after.mask.shape, np.uint8)
    for x, y, radius in after.screw_circles:
        assert after.mask[y, x] == 0
        cv2.circle(allowed, (x, y), radius, 255, cv2.FILLED)
    assert np.array_equal(before.mask[allowed == 0], after.mask[allowed == 0])
    assert after.mask[round(50 * scale), round(60 * scale)] == 255
    assert np.all(after.mask <= before.mask)  # Never fill a missing segment.
    assert np.array_equal(image, original)


@pytest.mark.parametrize('defect', ['notch', 'gap'])
def test_real_edge_defects_stay_ng_after_screw_removal(processor, defect):
    processor.detection_config['screw_removal_enabled'] = True
    image = case_with_screws(defect)
    cv2.setRNGSeed(42)
    analysis = processor.inspection.analyze_crop(image)
    assert len(analysis.screw_circles) == 4
    assert analysis.result == 'NG'


@pytest.mark.parametrize('thickness_enabled', [False, True])
def test_live_and_legacy_inspection_both_use_screw_removal(processor, thickness_enabled):
    processor.detection_config['sealant_thickness_enabled'] = thickness_enabled
    processor.detection_config.update(screw_removal_enabled=True, expected_case_count=1)
    image = case_with_screws()
    box = [0, 0, image.shape[1], image.shape[0]]
    cv2.setRNGSeed(42)
    assert processor.inspection.observe(image, box) == 'Pass'
    cv2.setRNGSeed(42)
    assert not processor.inspection.inspect(image, [box]).is_ng
    processor.detection_config['screw_removal_enabled'] = False
    cv2.setRNGSeed(42)
    assert processor.inspection.observe(image, box) == ('Pass' if thickness_enabled else 'NG')
    cv2.setRNGSeed(42)
    assert processor.inspection.inspect(image, [box]).is_ng is (not thickness_enabled)


def test_tiny_crop_and_absent_circles_are_left_unchanged(processor):
    processor.detection_config['screw_removal_enabled'] = True
    for mask in [np.zeros((100, 100), np.uint8), np.full((20, 20), 255, np.uint8)]:
        cleaned, circles = processor.inspection._remove_screw_circles(mask)
        assert np.array_equal(cleaned, mask)
        assert circles == ()


def test_default_and_older_ini_screw_removal_settings(tmp_path):
    config = ConfigManager(tmp_path / 'config.ini')
    assert config.get_detection_config()['screw_removal_enabled'] is False
    del config.config['DETECTION_SETTINGS']['screw_removal_enabled']
    assert config.get_detection_config()['screw_removal_enabled'] is False


@pytest.mark.parametrize('key,value', [
    ('screw_min_radius_ratio', '0'),
    ('screw_max_radius_ratio', 'nan'),
    ('screw_corner_width_ratio', '.5'),
    ('screw_corner_height_ratio', '-.1'),
    ('screw_min_radius_ratio', '.15'),
])
def test_invalid_screw_detection_geometry_is_rejected(tmp_path, key, value):
    config = ConfigManager(tmp_path / 'config.ini')
    config.config['DETECTION_SETTINGS'][key] = value
    with pytest.raises(ValueError):
        config.get_detection_config()


@pytest.mark.parametrize('enabled', [True, False])
def test_offline_overlay_and_report_identify_removed_screws(tmp_path, enabled):
    config = ConfigManager()
    config.config['DETECTION_SETTINGS']['screw_removal_enabled'] = str(enabled)
    with open(config.config_file, 'w') as stream:
        config.config.write(stream)
    path = tmp_path / 'case.png'
    original = cv2.imencode('.png', case_with_screws())[1].tobytes()
    path.write_bytes(original)
    script = Path(__file__).resolve().parents[1] / 'inspect_case_images.py'
    completed = subprocess.run([sys.executable, str(script), str(path)], cwd=tmp_path,
                               capture_output=True, text=True, timeout=20)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(path.with_name(path.name + '.inspection.json').read_text())
    assert report['result'] == 'Pass'
    assert report['screw_removal_enabled'] is enabled
    assert len(report['removed_screw_circles']) == (4 if enabled else 0)
    assert report['before_screw_removal']['result'] == 'Pass'
    assert 'before=Pass, after=Pass' in completed.stdout
    overlay = cv2.imdecode(np.frombuffer(Path(report['overlay']).read_bytes(), np.uint8),
                           cv2.IMREAD_COLOR)
    before = cv2.imdecode(np.frombuffer(
        Path(report['before_screw_removal']['overlay']).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    # The right-hand mask panel visibly loses the screw disk only when enabled.
    mask_panel_x = 120 + 12
    assert before[9, mask_panel_x + 9].tolist() == [255, 255, 255]
    assert overlay[9, mask_panel_x + 9].tolist() == ([0, 0, 0] if enabled else [255, 255, 255])
    if enabled:
        x, y, radius = report['removed_screw_circles'][0]
        assert overlay[y, x + radius].tolist() == [0, 255, 255]
    else:
        assert report['before_screw_removal']['judged_polygon'] == report['judged_polygon']
    assert len(list(tmp_path.glob('*.inspection.png'))) == 2
    assert path.read_bytes() == original
