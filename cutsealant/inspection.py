"""Inspection functionality extracted from CutSealant V6.0.7."""
from dataclasses import dataclass

import cv2
import numpy as np

@dataclass(frozen=True)
class InspectionResult:
    """Snapshot: True in by_box means NG; carriers with missing cases are also NG."""
    is_ng: bool
    by_box: dict[str, bool]


@dataclass(frozen=True)
class CropAnalysis:
    """One crop's judgment and the exact segmentation/contours behind it."""
    result: str
    mask: object = None
    contour: object = None
    approximation: object = None
    centers: object = None
    error: str = ''
    screw_circles: tuple = ()
    raw_mask: object = None
    thickness: object = None
    shape_source: str = 'outer'
    polygon_solidity: object = None
    shape_passed: object = None


@dataclass(frozen=True)
class ThicknessAnalysis:
    """Pixel measurements along the sealant's enclosed inner boundary."""
    passed: bool
    required_width: float
    required_run_length: float
    minimum_width: object = None
    thin_segments: tuple = ()
    reason: str = ''
    reference_width: object = None
    inner_contour: object = None
    configured_width: object = None


class SealantInspector:
    """Composed service; context supplies shared application interfaces."""

    def __init__(self, context):
        self.context = context

    def inspect(self, frame, boxes):
        """Analyze detected crops and return an independent result snapshot."""
        is_ng = self._cut_sealant_detection(frame, boxes)
        return InspectionResult(is_ng, dict(self.context.sealant_detection_results))

    def observe(self, frame, box):
        """Judge one original-resolution crop: Pass, NG, or Unavailable.

        Missing image data and calculation errors are not quality decisions.
        A usable crop without a sealant contour is an evaluated NG.
        """
        ctx = self.context
        try:
            x1, y1, x2, y2 = map(int, box)
            height, width = frame.shape[:2]
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                return 'Unavailable'
            return self.analyze_crop(frame[y1:y2, x1:x2]).result
        except Exception as exc:
            if ctx.logger:
                ctx.logger.log_error('sealant_observation_error', exc, {'box': list(map(int, box))})
            return 'Unavailable'

    def analyze_crop(self, crop):
        """Shared live/offline algorithm; coordinates in returned contours are crop-local."""
        ctx = self.context
        try:
            if crop is None or crop.size == 0:
                return CropAnalysis('Unavailable', error='Empty or unreadable image')
            lightness = cv2.cvtColor(crop, cv2.COLOR_BGR2HLS)[:, :, 1]
            if lightness.size < ctx.detection_config['kmeans_clusters']:
                return CropAnalysis('Unavailable', error='Fewer pixels than K-means clusters')
            segmented, centers = ctx._img_kmeans(lightness)
            brightest = int(np.max(centers))
            mask = cv2.inRange(segmented, brightest, brightest)
            cleaned, screw_circles = self._remove_screw_circles(mask)
            return self.analyze_mask(cleaned, centers, screw_circles=screw_circles, raw_mask=mask)
        except Exception as exc:
            if ctx.logger:
                ctx.logger.log_error('sealant_observation_error', exc)
            return CropAnalysis('Unavailable', error=str(exc))

    def analyze_mask(self, mask, centers, *, screw_circles=(), raw_mask=None):
        """Judge a segmentation mask, allowing a comparison from one K-means run."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return CropAnalysis('NG', mask=mask, centers=centers,
                                screw_circles=screw_circles, raw_mask=raw_mask)
        contour = max(contours, key=cv2.contourArea)
        thickness = (self._check_thickness(mask, contour)
                     if self.context.detection_config.get('sealant_thickness_enabled', True)
                     else None)
        # The inner edge follows the case; external screw branches must not turn
        # an otherwise intact sealant loop into a non-convex quality failure.
        inner = thickness.inner_contour if thickness is not None else None
        shape_contour = inner if inner is not None else contour
        approximation = self._approximate_contour(shape_contour)
        hull_area = cv2.contourArea(cv2.convexHull(approximation)) if approximation is not None else 0
        solidity = cv2.contourArea(approximation) / hull_area if hull_area > 0 else 0.
        shape_passed = bool(self.context._loop_closed_identify(shape_contour))
        if inner is not None:
            # Small raster changes can add a shallow concave vertex to an intact
            # edge. Limit the missing polygon area rather than vetoing any notch.
            shape_passed |= solidity >= self.context.detection_config.get(
                'sealant_min_polygon_solidity', .98)
        result = ('Pass' if shape_passed and (thickness is None or thickness.passed) else 'NG')
        return CropAnalysis(result, mask, contour, approximation, centers,
                            screw_circles=screw_circles, raw_mask=raw_mask, thickness=thickness,
                            shape_source='inner' if inner is not None else 'outer',
                            polygon_solidity=solidity, shape_passed=shape_passed)

    def _check_thickness(self, mask, contour):
        """Reject sustained narrow sealant, without smoothing or filling its mask.

        Measure the distance from each inner-boundary pixel to the exterior of
        the selected outer contour. Unlike a polygon approximation, this keeps
        one-pixel connections visible. Short narrow runs are tolerated because
        corners and rasterization can create isolated thin pixels.
        """
        config = self.context.detection_config
        short_side = min(mask.shape)
        required_width = max(1., short_side * config.get('sealant_min_width_ratio', .015))
        configured_width = required_width
        required_run = max(1., short_side * config.get('sealant_thin_run_ratio', .05))
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [contour], -1, 255, cv2.FILLED)
        component = cv2.bitwise_and(mask, filled)
        contours, hierarchy = cv2.findContours(component, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        outer_index = max(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]))
        children = ([] if hierarchy is None else
                    [i for i, entry in enumerate(hierarchy[0]) if entry[3] == outer_index])
        inner = max((contours[i] for i in children), key=cv2.contourArea, default=None)
        # A screw hole or tiny noise pocket is not the case's enclosed interior.
        if inner is None or cv2.contourArea(inner) < .25 * cv2.contourArea(contour):
            return ThicknessAnalysis(False, required_width, required_run,
                                     reason='No substantial enclosed sealant loop')

        # Padding supplies a real exterior even when the contour touches a crop edge.
        distances = cv2.distanceTransform(np.pad(filled, 1), cv2.DIST_L2,
                                         cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        points = inner.reshape(-1, 2)
        widths = distances[points[:, 1], points[:, 0]]
        reference_width = float(np.median(widths))
        relative_ratio = config.get('sealant_relative_width_ratio', .5)
        if relative_ratio > 0:
            # At small resolutions, long one-pixel bands can be healthy. Detect
            # local thinning relative to the intact majority of this same loop.
            required_width = max(1., min(required_width, reference_width * relative_ratio))
        narrow = widths + 1e-6 < required_width
        # Start at a non-narrow pixel so a run crossing the contour's arbitrary
        # start/end index is measured as a single cyclic run.
        if np.any(~narrow):
            offset = -int(np.flatnonzero(~narrow)[0])
            points = np.roll(points, offset, axis=0)
            narrow = np.roll(narrow, offset)
        indices = np.flatnonzero(narrow)
        groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        segments = []
        for group in groups:
            if not len(group):
                continue
            segment = points[group]
            length = float(np.linalg.norm(np.diff(segment, axis=0), axis=1).sum())
            if np.all(narrow):
                length += float(np.linalg.norm(segment[-1] - segment[0]))
            # Pixel centers cover one additional pixel along the run.
            if length + 1 >= required_run:
                segments.append(segment.copy())
        return ThicknessAnalysis(not segments, required_width, required_run,
                                 float(widths.min()), tuple(segments),
                                 'Sustained thin sealant' if segments else '',
                                 reference_width, inner, configured_width)

    def _cut_sealant_detection(self, frame, boxes):
        """Detect if sealant is properly cut and store individual results"""
        ctx = self.context
        expected_count = ctx.detection_config.get('expected_case_count', 4)

        frame_hsl = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        ctx.sealant_detection_results = {}

        for idx, box in enumerate(boxes):
            box_key = f"{box[0]}_{box[1]}_{box[2]}_{box[3]}"
            # Invalid crops and missing contours must remain NG instead of being
            # silently skipped as Pass.
            ctx.sealant_detection_results[box_key] = True
            try:
                crop_img = frame_hsl[box[1]:box[3], box[0]:box[2], :]
                if crop_img.size == 0:
                    continue

                kmeans_img, center = ctx._img_kmeans(crop_img[:, :, 1])
                seg_sealant = cv2.inRange(kmeans_img, max(center), max(center))
                seg_sealant, _ = self._remove_screw_circles(seg_sealant)

                ctx.sealant_detection_results[box_key] = (
                    self.analyze_mask(seg_sealant, center).result != 'Pass')

            except Exception as e:
                error_msg = f"Sealant detection error: {e}"
                print(error_msg)
                if ctx.logger:
                    ctx.logger.log_error("sealant_detection_error", e, {
                        "box_index": idx,
                        "box_coordinates": box.tolist() if hasattr(box, 'tolist') else str(box)
                    })
                continue

        return (
            len(boxes) != expected_count
            or len(ctx.sealant_detection_results) != expected_count
            or any(ctx.sealant_detection_results.values())
        )

    def _remove_screw_circles(self, mask):
        """Exclude compact bright disks near corners, without closing/filling the edge.

        Opening is used only to locate thick screw heads. The actual sealant mask
        keeps its original pixels except inside the detected disks. Corner limits
        prevent bright circles in the interior from being treated as mounting screws.
        """
        config = self.context.detection_config
        if not config.get('screw_removal_enabled', False) or min(mask.shape) < 24:
            return mask, ()
        height, width = mask.shape
        short_side = min(height, width)
        min_radius = short_side * config.get('screw_min_radius_ratio', .025)
        max_radius = short_side * config.get('screw_max_radius_ratio', .10)
        corner_width = width * config.get('screw_corner_width_ratio', .23)
        corner_height = height * config.get('screw_corner_height_ratio', .17)
        opening_radius = max(1, round(min_radius))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (2 * opening_radius + 1,) * 2)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel,
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(opened)
        candidates = {}
        for label in range(1, count):
            cx, cy = centers[label]
            if not ((cx < corner_width or cx >= width - corner_width)
                    and (cy < corner_height or cy >= height - corner_height)):
                continue
            # Inspect only this component's bounding box, rather than a full-size
            # label mask for every bright dot in the crop.
            x, y, w, h, area = map(int, stats[label])
            points = cv2.findNonZero((labels[y:y+h, x:x+w] == label).astype(np.uint8))
            (local_x, local_y), radius = cv2.minEnclosingCircle(points)
            if not min_radius <= radius <= max_radius:
                continue
            if area / (np.pi * radius * radius) < .6:
                continue
            corner = (int(cx >= width / 2), int(cy >= height / 2))
            # At most one screw per corner; prefer the largest compact disk.
            if corner not in candidates or area > candidates[corner][0]:
                circle = (round(local_x + x), round(local_y + y), int(np.ceil(radius)))
                candidates[corner] = (area, circle)
        circles = tuple(candidates[corner][1] for corner in sorted(candidates))
        if not circles:
            return mask, ()
        cleaned = mask.copy()
        for x, y, radius in circles:
            # No extra padding: even one added pixel can erase a neighboring edge.
            cv2.circle(cleaned, (x, y), radius, 0, cv2.FILLED)
        return cleaned, circles

    def _loop_closed_identify(self, cnt):
        """Check if contour is a closed loop"""
        approx = self._approximate_contour(cnt)
        return False if approx is None else cv2.isContourConvex(approx)

    @staticmethod
    def _approximate_contour(cnt):
        """The same polygon is used for judgment and the offline contour overlay."""
        if len(cnt) < 3:
            return None
        epsilon = 0.02 * cv2.arcLength(cnt, True)
        return cv2.approxPolyDP(cnt, epsilon, True)

    def _img_kmeans(self, img):
        """K-means clustering for image segmentation"""
        ctx = self.context
        Z = img.reshape(-1).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1)

        ret, label, center = cv2.kmeans(
            Z,
            ctx.detection_config['kmeans_clusters'],
            None,
            criteria,
            ctx.detection_config['kmeans_rounds'],
            cv2.KMEANS_RANDOM_CENTERS
        )
        center = center.astype(np.uint8)
        res = center[label.flatten()]

        return res.reshape(img.shape), center
