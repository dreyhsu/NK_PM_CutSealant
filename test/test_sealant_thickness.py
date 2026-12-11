"""Quality regressions for narrow sealant that still forms a convex outer loop."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from cutsealant.config import ConfigManager
from inspect_case_images import image_paths, inspect_image


TRANSFER_ROOT = Path(__file__).resolve().parents[1] / 'transfer'
TRANSFER_IMAGE = (TRANSFER_ROOT / 'ng' /
                  '20261211_105516_895876_carrier_000002_position_04_frame_000000528.png')
GROUND_TRUTH = [pytest.param(path, expected, id=label + '_' + path.stem.split('_carrier_')[1])
                for label, expected in [('ok', 'Pass'), ('ng', 'NG')]
                for path in image_paths([TRANSFER_ROOT / label])]


def sealant_mask(narrow_length=0, scale=1, gap=False):
    mask = np.zeros((200, 120), np.uint8)
    cv2.rectangle(mask, (20, 20), (99, 179), 255, 2)
    if narrow_length:
        mask[120:120 + narrow_length, 18:23] = 0
        if not gap:
            mask[120:120 + narrow_length, 20] = 255
    return cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


@pytest.mark.parametrize('scale', [1, 2, 3])
@pytest.mark.parametrize('narrow_length,expected', [(0, 'Pass'), (2, 'Pass'), (16, 'NG')])
def test_width_and_sustained_length_across_scales(processor, scale, narrow_length, expected):
    mask = sealant_mask(narrow_length, scale)
    before = mask.copy()
    analysis = processor.inspection.analyze_mask(mask, None)
    # The original polygon heuristic passes even the long one-pixel connection.
    assert processor._loop_closed_identify(analysis.contour)
    assert analysis.result == expected
    assert analysis.thickness.passed == (expected == 'Pass')
    if expected == 'NG':
        assert analysis.thickness.thin_segments
        assert analysis.thickness.minimum_width < analysis.thickness.required_width
    assert np.array_equal(mask, before)


@pytest.mark.parametrize('mode', ['gap', 'solid', 'screw_hole'])
def test_requires_an_enclosed_case_interior(processor, mode):
    mask = sealant_mask(16, gap=True) if mode == 'gap' else np.zeros((200, 120), np.uint8)
    if mode != 'gap':
        cv2.rectangle(mask, (20, 20), (99, 179), 255, -1)
    if mode == 'screw_hole':
        cv2.circle(mask, (60, 80), 4, 0, -1)
    analysis = processor.inspection.analyze_mask(mask, None)
    assert analysis.result == 'NG'
    assert analysis.thickness.reason == 'No substantial enclosed sealant loop'


def test_contour_start_index_does_not_split_a_thin_run(processor, monkeypatch):
    mask = sealant_mask(16)
    find_contours = cv2.findContours

    def shifted_contours(*args, **kwargs):
        contours, hierarchy = find_contours(*args, **kwargs)
        shifted = []
        for contour in contours:
            in_thin_run = np.flatnonzero(np.all(contour[:, 0] == [20, 128], axis=1))
            shifted.append(np.roll(contour, -int(in_thin_run[0]), axis=0)
                           if len(in_thin_run) else contour)
        return shifted, hierarchy

    normal = processor.inspection.analyze_mask(mask, None)
    monkeypatch.setattr(cv2, 'findContours', shifted_contours)
    shifted = processor.inspection.analyze_mask(mask, None)
    assert shifted.result == normal.result == 'NG'
    assert [segment.tolist() for segment in shifted.thickness.thin_segments] == [
        segment.tolist() for segment in normal.thickness.thin_segments]


@pytest.mark.parametrize('screws', [False, True])
@pytest.mark.parametrize('seed', [0, 1, 42, 123])
def test_transfer_lower_left_break_is_ng_in_live_and_aggregate(processor, screws, seed):
    image = cv2.imread(str(TRANSFER_IMAGE))
    assert image is not None
    processor.detection_config.update(screw_removal_enabled=screws, expected_case_count=1)
    cv2.setRNGSeed(seed)
    analysis = processor.inspection.analyze_crop(image)
    assert processor._loop_closed_identify(analysis.contour)
    assert analysis.result == 'NG'
    assert analysis.thickness.minimum_width == 1
    assert any(np.any((segment[:, 0] >= 22) & (segment[:, 0] <= 25)
                         & (segment[:, 1] >= 129) & (segment[:, 1] <= 136))
               for segment in analysis.thickness.thin_segments)
    box = [0, 0, image.shape[1], image.shape[0]]
    cv2.setRNGSeed(seed)
    assert processor.inspection.observe(image, box) == 'NG'
    cv2.setRNGSeed(seed)
    assert processor.inspection.inspect(image, [box]).is_ng


def test_offline_report_marks_the_actual_thin_segment(processor, tmp_path):
    # Copy input so the historical evidence and original report stay immutable.
    path = tmp_path / TRANSFER_IMAGE.name
    original = TRANSFER_IMAGE.read_bytes()
    path.write_bytes(original)
    processor.detection_config.update(ConfigManager(tmp_path / 'config.ini').get_detection_config())
    report = inspect_image(path, processor.inspection, 42)
    assert report['result'] == report['before_screw_removal']['result'] == 'NG'
    assert report['thickness_check']['reason'] == 'Sustained thin sealant'
    check = report['thickness_check']
    assert check['configured_width_pixels'] == pytest.approx(113 * .015)
    assert check['required_width_pixels'] == pytest.approx(min(
        113 * .015, check['reference_width_pixels'] * .5))
    assert report['shape_source'] == 'inner'
    overlay = cv2.imread(report['overlay'])
    assert overlay[132, 23].tolist() == [0, 0, 255]
    x, y = report['judged_polygon'][0]
    assert overlay[y, x].tolist() == [0, 210, 0]  # Convex polygon, failing thickness.
    assert path.read_bytes() == original


def test_repairing_only_the_reported_break_restores_pass(processor):
    cv2.setRNGSeed(42)
    original = processor.inspection.analyze_crop(cv2.imread(str(TRANSFER_IMAGE)))
    repaired = original.mask.copy()
    repaired[129:137, 23:26] = 255
    analysis = processor.inspection.analyze_mask(repaired, original.centers)
    assert original.result == 'NG'
    assert analysis.result == 'Pass'


@pytest.mark.parametrize('touches_border', [False, True])
def test_intact_slanted_and_crop_edge_loops_pass(processor, touches_border):
    mask = np.zeros((200, 120), np.uint8)
    points = ([[0, 0], [119, 0], [119, 199], [0, 199]] if touches_border else
              [[20, 20], [90, 25], [100, 170], [30, 180]])
    cv2.polylines(mask, [np.array(points, np.int32)], True, 255, 2)
    assert processor.inspection.analyze_mask(mask, None).result == 'Pass'


def test_entire_loop_below_minimum_width_is_ng(processor):
    processor.detection_config['sealant_relative_width_ratio'] = 0  # Strict absolute-width mode.
    mask = np.zeros((200, 120), np.uint8)
    cv2.rectangle(mask, (20, 20), (99, 179), 255, 1)
    analysis = processor.inspection.analyze_mask(mask, None)
    assert analysis.result == 'NG'
    assert len(analysis.thickness.thin_segments) == 1


def test_config_defaults_old_ini_and_disabling_check(processor, tmp_path):
    config = ConfigManager(tmp_path / 'config.ini')
    assert config.get_detection_config()['sealant_thickness_enabled'] is True
    for key in ('sealant_thickness_enabled', 'sealant_min_width_ratio', 'sealant_thin_run_ratio',
                'sealant_relative_width_ratio', 'sealant_min_polygon_solidity'):
        del config.config['DETECTION_SETTINGS'][key]
    options = config.get_detection_config()
    assert options['sealant_thickness_enabled'] is True
    assert options['sealant_min_width_ratio'] == .015
    assert options['sealant_thin_run_ratio'] == .05
    assert options['sealant_relative_width_ratio'] == .5
    assert options['sealant_min_polygon_solidity'] == .98
    processor.detection_config['sealant_thickness_enabled'] = False
    analysis = processor.inspection.analyze_mask(sealant_mask(16), None)
    assert analysis.result == 'Pass' and analysis.thickness is None


@pytest.mark.parametrize('key', ['sealant_min_width_ratio', 'sealant_thin_run_ratio'])
@pytest.mark.parametrize('value', ['0', '-.1', 'nan', 'inf', '.5'])
def test_invalid_thickness_settings_are_rejected(tmp_path, key, value):
    config = ConfigManager(tmp_path / 'config.ini')
    config.config['DETECTION_SETTINGS'][key] = value
    with pytest.raises(ValueError, match=key):
        config.get_detection_config()


@pytest.mark.parametrize('seed', [0, 1, 2, 3, 4, 42, 123, 999])
@pytest.mark.parametrize('path,expected', GROUND_TRUTH)
def test_ground_truth_crops_match_labels(processor, path, expected, seed):
    processor.detection_config['screw_removal_enabled'] = False
    image = cv2.imread(str(path))
    assert image is not None
    cv2.setRNGSeed(seed)
    analysis = processor.inspection.analyze_crop(image)
    assert analysis.result == expected, (path.name, seed, analysis.thickness)
    assert analysis.shape_source == 'inner'
    assert analysis.thickness.passed is (expected == 'Pass')


@pytest.mark.parametrize('variant', ['darker', 'brighter', 'smaller', 'larger'])
@pytest.mark.parametrize('path,expected', GROUND_TRUTH)
def test_ground_truth_under_exposure_and_resize_changes(processor, path, expected, variant):
    image = cv2.imread(str(path))
    if variant in ('darker', 'brighter'):
        gain = .8 if variant == 'darker' else 1.2
        image = np.clip(image.astype(float) * gain, 0, 255).astype(np.uint8)
    else:
        scale = .8 if variant == 'smaller' else 1.2
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)
    cv2.setRNGSeed(42)
    analysis = processor.inspection.analyze_crop(image)
    assert analysis.result == expected, (path.name, variant, analysis.thickness)


def test_small_polygon_dent_tolerance_is_configurable(processor):
    path = TRANSFER_ROOT / 'ok' / '20261211_161232_946575_carrier_000003_position_04_frame_000006905.png'
    image = cv2.resize(cv2.imread(str(path)), None, fx=1.2, fy=1.2)
    cv2.setRNGSeed(42)
    relaxed = processor.inspection.analyze_crop(image)
    assert relaxed.result == 'Pass'
    assert relaxed.thickness.passed
    assert .98 < relaxed.polygon_solidity < 1
    processor.detection_config['sealant_min_polygon_solidity'] = 1
    cv2.setRNGSeed(42)
    strict = processor.inspection.analyze_crop(image)
    assert strict.result == 'NG' and not strict.shape_passed


def test_uniform_one_pixel_band_is_not_a_local_break(processor):
    mask = np.zeros((200, 120), np.uint8)
    cv2.rectangle(mask, (20, 20), (99, 179), 255, 1)
    analysis = processor.inspection.analyze_mask(mask, None)
    assert analysis.result == 'Pass'
    assert analysis.thickness.reference_width == 1
    assert analysis.thickness.required_width == 1


@pytest.mark.parametrize('value', ['-.1', 'nan', 'inf', '1.1'])
def test_invalid_relative_width_setting_is_rejected(tmp_path, value):
    config = ConfigManager(tmp_path / 'config.ini')
    config.config['DETECTION_SETTINGS']['sealant_relative_width_ratio'] = value
    with pytest.raises(ValueError, match='sealant_relative_width_ratio'):
        config.get_detection_config()


@pytest.mark.parametrize('value', ['0', '-.1', 'nan', 'inf', '1.1'])
def test_invalid_polygon_solidity_setting_is_rejected(tmp_path, value):
    config = ConfigManager(tmp_path / 'config.ini')
    config.config['DETECTION_SETTINGS']['sealant_min_polygon_solidity'] = value
    with pytest.raises(ValueError, match='sealant_min_polygon_solidity'):
        config.get_detection_config()
