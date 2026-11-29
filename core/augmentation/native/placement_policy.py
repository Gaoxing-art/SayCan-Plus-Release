"""Bounded direct-coordinate relocation policy; no model or GPU dependency.

These pure checks support a new raw-Train run. A generated candidate still
requires independent visual review before it can become a training input.
"""
from __future__ import annotations

import math

VERSION = "sam2-recognizable-source4-v1-20261026"
MAX_BBOX_OVERLAP_FRACTION = 0.10
MAX_ATTEMPTS = 3
PLAN_KEYS = frozenset(("destination_center_pixel", "rotation_degrees_clockwise",
                       "support_observation", "no_position_reason"))
SOURCE_KEYS = frozenset(("decision", "observation", "findings"))
REVIEW_KEYS = frozenset(("placement_decision", "observation", "hard_failures",
                         "advisories", "source_mask_findings"))
HARD_CODES = frozenset(("GROSS_FLOATING", "GROSS_IMPOSSIBLE_INTERSECTION",
                        "PROTECTED_ORIGINAL_REMOVED", "INSERTED_OBJECT_ABSENT"))
ADVISORY_CODES = frozenset(("SUPPORT_UNCERTAIN", "MINOR_OCCLUSION",
                            "MINOR_EDGE_OR_LIGHTING", "REVIEW_UNCERTAIN"))
BLOCKING_ADVISORY_CODES = frozenset(("REVIEW_UNCERTAIN",))
MASK_CODES = frozenset(("EXTRA_SOURCE_OBJECT_PIXELS", "MISSING_SOURCE_OBJECT_PIXELS",
                        "SOURCE_MASK_UNCERTAIN"))

# A genuine absent/wrong object fails; minor cosmetic source imperfections
# do not erase recognizable identity and visible state details.

SOURCE_SYSTEM = r'''Check one extracted foreground against its frozen reference.
Image 1 is the full reference, Image 2 its target context crop, Image 3 the
SAM2 foreground on gray. Gray means transparency, not a missing rendered scene.

Acceptance criterion: the MAIN TARGET OBJECT and its KEY VISIBLE APPEARANCE /
STATE DETAILS must remain recognizable. This is not a perfect-outline test.
Examples of relevant details are visible dirt, damage, food or liquid contents;
do not classify task states and do not require unseen parts to be reconstructed.

PASS if an ordinary viewer can identify the intended object and those details.
Allow the original view's occlusion, a partly visible body, missing peripheral
handle portions, irregular mask boundaries, holes from overlapping items, and
attached background or support fragments when they do not obscure the target.
A nearby supporting plate, rack edge or underlying cloth is not by itself a
reason to fail. Preserve the supplied foreground; do not demand resegmentation.
Record such imperfections honestly in observation, not as blocking findings.

FAIL only when the extraction is the WRONG object or the target is absent /
unrecognizable, or key visible state evidence is actually lost (for example a
bare container ring while all visible food/liquid has disappeared). A partial
outline alone is insufficient evidence of failure. If recognizable but imperfect,
prefer PASS; if genuinely unsure, use UNCERTAIN, which proceeds with a warning.
Do not invent hidden content, resize, repaint or change the source.

Return exactly one bare JSON object:
{"decision":"PASS","observation":"recognizable target and retained visible details; note any imperfections","findings":[]}
Only decision, observation, findings. decision is PASS, FAIL or UNCERTAIN.
Each finding has exactly {"code":"MISSING_SOURCE_OBJECT_PIXELS","evidence":"concrete loss of target identity or key details"}.
Allowed codes: EXTRA_SOURCE_OBJECT_PIXELS, MISSING_SOURCE_OBJECT_PIXELS,
SOURCE_MASK_UNCERTAIN. PASS requires findings=[]; FAIL requires clear target/detail
loss rather than cosmetic faults; UNCERTAIN requires SOURCE_MASK_UNCERTAIN.'''

PLAN_SYSTEM = r'''Find ONE plausible new location for one fixed-size object.
Image 1 is the original full scene, Image 2 the complete selected reference,
and Image 3 the extracted foreground. An inspection guide marks the protected
original box in red and rejected locations in orange. Marks are not scene content.
All coordinates and dimensions are ORIGINAL-CANVAS PIXELS, never [0,1000].

Keep the original object's visible foreground unchanged and add exactly ONE reference object elsewhere.
Its supplied width and height are fixed. Do not resize, stretch, crop, complete,
repaint, or change its perspective. Translation and any physically reasonable
in-plane rotation are allowed. Choose the angle to suit the visible support
and object; do not rotate liquid containers into an implausible pouring pose.
Use clockwise degrees in [0,360), including non-right angles when appropriate.
Scale stays 1.0. Rotation changes the axis-aligned bounding box, not object size.
Prefer no rotation when a natural placement is available.

Prefer no overlap with protected_original_bbox_pixel. A small BOX overlap is
allowed: intersection_area/original_box_area <= 0.10 AND
intersection_area/new_box_area <= 0.10. These are coverage fractions, not IoU.
An identical box is forbidden. The original object's actual segmented foreground
pixels remain protected: use only background corners of its red bounding box,
never paste over its visible body. Code checks both fractions and actual pixels.
Keep the complete fixed-size object inside the canvas; do not clip it to fit.

Also exclude every previous rejected location. A new box is rejected if its
IoU with any previous box is >=0.5 OR their center distance is less than half
the new box's shorter side. A tiny shift or rotation in the same place is not
a new attempt. Inspect the orange boxes and previous feedback before choosing.

Consider two or three plausible locations internally; return only the best ONE.
Prefer a visible counter or tabletop at a compatible depth. Stove grates, sink
edges, boards, racks, and partial contact can also support an object. Small
natural overlaps of OTHER, unprotected clutter are allowed. Do not demand a
perfectly empty rectangle or perfect contact shadows. Do not embed a container
in another occupied container, food, or a wall; do not place it in midair.

Mild uncertainty about contact or minor occlusion is not a reason to return null:
propose the best geometrically valid, physically plausible position for rendered
review. Return null only when no such placement can be proposed; state the
specific obstacle. Do not invent a support or relax the red/orange constraints.

Return exactly one bare JSON object with these four keys:
{"destination_center_pixel":[640,360],"rotation_degrees_clockwise":0,"support_observation":"visible support; mention any specific uncertainty","no_position_reason":""}
The center must contain two INTEGER native pixel coordinates. Code derives the
four box coordinates from the fixed size. Never output size, scale, bbox, or
alternative candidates. For no position use destination_center_pixel=null,
rotation_degrees_clockwise=0, support_observation="", and a nonempty
no_position_reason. The example is syntax only.'''

REVIEW_SYSTEM = r'''Independently review ONE added object's physical placement
and foreground integrity. Image 1 is the original scene; Image 2 the complete
selected reference; Image 3 its object context crop; Image 4 the final candidate;
Image 5 the candidate object context crop; Image 6 an inspection guide; Image 7
the extracted foreground on neutral gray. Gray means transparency.

This is an ADDITION. The protected original object MUST REMAIN. Its continued
presence is expected, never an unwanted remnant. Exactly one additional copy
should appear relative to the original scene; other existing objects may remain.
The new and original bounding BOXES may overlap by up to 10% of EACH box's area;
this is permitted background-box overlap, not removal of the original foreground.
Do not reject merely because the two boxes touch or slightly overlap.

The program supplies scale-one rigid-transform and preservation evidence.
Non-right-angle rotation requires deterministic pixel interpolation; this is
not resizing. Judge whether the complete visible object and its contents remain.
Check whether the new position makes physical sense. Small ordinary occlusions,
edge placement, partial support, stove grates, sink edges and natural contact are
allowed. Do not require a completely empty rectangle, an uninterrupted flat
surface, or a perfect shadow. A partly hidden base alone does not make support
uncertain if visible scene geometry provides a plausible support. A visible
counter is preferable to an implausible pile-up.

Reject a clear substantial physical contradiction: a bowl pushed inside another
occupied bowl or into its food; a bowl placed through a bread/food item instead
of resting on a plausible surface; or an object embedded in a vertical wall
with no support. Use GROSS_IMPOSSIBLE_INTERSECTION for clear impossible
penetration and GROSS_FLOATING for a clear unsupported gap. Ordinary 2D overlap
or touching alone is not proof of penetration. A thin burner grate can support
an object. Cite what is visible instead of speculating.

Use EXACTLY the same source standard as the initial check: MAIN TARGET OBJECT
and KEY VISIBLE APPEARANCE / STATE DETAILS remain recognizable. Do not reinstate
a stricter complete-outline requirement at final review. Source-view occlusion,
partial silhouettes, absent peripheral handles, mask holes, attached support or
background fragments are nonblocking when identity and key details remain clear.
A plate, rack edge or cloth accompanying the recognizable target is not by
itself a rejection. Mention imperfections as advisories or in observation.
Use source_mask_findings only if the target is wrong/absent/unrecognizable, or
important visible evidence such as all container contents has actually vanished.
Recognizable but imperfect sources should pass this completeness criterion.
Mere source doubt uses SOURCE_MASK_UNCERTAIN and does not force a drop.
Never invent invisible content. Physical placement still receives its own check.

An unclear contact point, mild perspective mismatch or imperfect shadow is an
advisory, not a reason to retry, when a plausible supporting surface is visible.
SUPPORT_UNCERTAIN is nonblocking. Use REVIEW_UNCERTAIN and FLAG only when image
quality prevents assessing a potentially major physical contradiction. Reject
clear gross floating, impossible wall/food penetration or an absent main object.
Do not invent a contradiction from ordinary overlap, partial support or occlusion.
Do not output new coordinates, edit instructions or multiple candidates.

Return exactly one bare JSON object with exactly these keys:
{"placement_decision":"ACCEPT","observation":"concrete reference and candidate facts","hard_failures":[],"advisories":[],"source_mask_findings":[]}
Each hard failure has exactly {"code":"GROSS_FLOATING","evidence":"visible
contradiction","confidence":"HIGH"}. Allowed hard codes: GROSS_FLOATING,
GROSS_IMPOSSIBLE_INTERSECTION, PROTECTED_ORIGINAL_REMOVED, INSERTED_OBJECT_ABSENT.
Each advisory has exactly {"code":"SUPPORT_UNCERTAIN","evidence":"visible
uncertainty"}. Allowed advisory codes: SUPPORT_UNCERTAIN, MINOR_OCCLUSION,
MINOR_EDGE_OR_LIGHTING, REVIEW_UNCERTAIN. Each source finding has exactly
{"code":"MISSING_SOURCE_OBJECT_PIXELS","evidence":"visible defect"}.
Allowed source codes: EXTRA_SOURCE_OBJECT_PIXELS, MISSING_SOURCE_OBJECT_PIXELS,
SOURCE_MASK_UNCERTAIN. placement_decision=REJECT when hard_failures is nonempty;
otherwise FLAG when REVIEW_UNCERTAIN is present; otherwise
ACCEPT, including with SUPPORT_UNCERTAIN, MINOR_OCCLUSION or MINOR_EDGE_OR_LIGHTING. Source findings
are independent and never silently discarded. No Markdown or extra text.'''


def system_for(phase):
    values = {"source": SOURCE_SYSTEM, "source_check": SOURCE_SYSTEM,
              "plan": PLAN_SYSTEM, "review": REVIEW_SYSTEM}
    if phase not in values:
        raise ValueError("Unsupported phase: " + str(phase))
    return values[phase]


def _text(value, label, nonempty=True):
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise ValueError("Invalid text: " + label)


def _findings(value, allowed, hard=False):
    if not isinstance(value, list):
        raise ValueError("Findings must be a list")
    for item in value:
        keys = {"code", "evidence", "confidence"} if hard else {"code", "evidence"}
        if not isinstance(item, dict) or set(item) != keys or item["code"] not in allowed:
            raise ValueError("Invalid finding schema/code")
        _text(item["evidence"], "evidence")
        if hard and item["confidence"] != "HIGH":
            raise ValueError("Uncertain hard failures must be advisories")


def validate(phase, value):
    """Return the unchanged parsed value, or raise ValueError on any schema error."""
    if not isinstance(value, dict):
        raise ValueError("One JSON object required")
    if phase == "plan":
        if set(value) != PLAN_KEYS:
            raise ValueError("Plan schema")
        center = value["destination_center_pixel"]
        angle = value["rotation_degrees_clockwise"]
        if type(angle) not in (int, float) or not math.isfinite(angle) or not 0 <= angle < 360:
            raise ValueError("Rotation must be a finite clockwise angle in [0,360)")
        _text(value["support_observation"], "support_observation", False)
        _text(value["no_position_reason"], "no_position_reason", False)
        if center is None:
            if angle or value["support_observation"] or not value["no_position_reason"].strip():
                raise ValueError("Null position needs only an honest reason")
        else:
            if not isinstance(center, list) or len(center) != 2 or any(type(x) is not int for x in center):
                raise ValueError("Center must be two integer original-canvas pixels")
            if not value["support_observation"].strip() or value["no_position_reason"]:
                raise ValueError("Position needs support and no skip reason")
    elif phase in ("source", "source_check"):
        if set(value) != SOURCE_KEYS or value["decision"] not in ("PASS", "FAIL", "UNCERTAIN"):
            raise ValueError("Source schema")
        _text(value["observation"], "observation")
        _findings(value["findings"], MASK_CODES)
        codes = {x["code"] for x in value["findings"]}
        if value["decision"] == "PASS" and codes:
            raise ValueError("Source PASS cannot have findings")
        if value["decision"] == "FAIL" and not codes.intersection(MASK_CODES - {"SOURCE_MASK_UNCERTAIN"}):
            raise ValueError("Source FAIL needs a clear missing/extra finding")
        if value["decision"] == "UNCERTAIN" and "SOURCE_MASK_UNCERTAIN" not in codes:
            raise ValueError("Source uncertainty needs evidence")
    elif phase == "review":
        if set(value) != REVIEW_KEYS:
            raise ValueError("Review schema")
        _text(value["observation"], "observation")
        _findings(value["hard_failures"], HARD_CODES, True)
        _findings(value["advisories"], ADVISORY_CODES)
        _findings(value["source_mask_findings"], MASK_CODES)
        blocked = any(x["code"] in BLOCKING_ADVISORY_CODES for x in value["advisories"])
        expected = "REJECT" if value["hard_failures"] else "FLAG" if blocked else "ACCEPT"
        if value["placement_decision"] != expected:
            raise ValueError("Review decision contradicts its evidence")
    else:
        raise ValueError("Unsupported phase: " + str(phase))
    return value


def check_attempt(attempt):
    if type(attempt) is not int or not 1 <= attempt <= MAX_ATTEMPTS:
        raise ValueError("Only rounds 1 through 3 are permitted")
    return attempt


def decide_source(receipt):
    """Keep clear major defects blocked; log source doubt and render for review."""
    try:
        if receipt.get("parse_success") is False:
            raise ValueError("Source parser did not succeed")
        value = receipt.get("parsed") if "parsed" in receipt else receipt
        validate("source", value)
    except (ValueError, TypeError, AttributeError):
        return {"decision": "SOURCE_CHECK_INVALID", "accepted": False, "retry": False}
    accepted = value["decision"] in ("PASS", "UNCERTAIN")
    return {"decision": "PASS_WITH_WARNING" if value["decision"] == "UNCERTAIN" else
            "PASS" if accepted else "SOURCE_MASK_FAIL", "accepted": accepted, "retry": False}


def decide_review(receipt, checks):
    """Return KEEP/RETRY/SOURCE_MASK_FAIL/PROGRAM_FAIL; preserve all warnings.

    The controller enforces the remaining round budget before using retry=True.
    Exact program evidence protects pixels but does not prove mask completeness.
    """
    required_true = ("object_pixels_exact_rotated_reference", "rigid_transform_scale_one",
                     "rotated_extent_not_clipped", "rotated_extent_exact", "transformed_mask_exact")
    required_zero = ("original_READY_changed_pixels", "outside_object_and_shadow_changed_pixels")
    if not isinstance(checks, dict) or any(checks.get(k) is not True for k in required_true) or any(
            type(checks.get(k)) is not int or checks[k] != 0 for k in required_zero):
        return {"decision": "PROGRAM_FAIL", "accepted": False, "retry": False}
    try:
        if "parsed" in receipt:
            if receipt.get("parse_success") is False:
                raise ValueError("Review parser did not succeed")
            value = receipt["parsed"]
        else:
            value = receipt
        validate("review", value)
    except (ValueError, TypeError, AttributeError):
        return {"decision": "REVIEW_INVALID", "accepted": False, "retry": True}
    if any(x["code"] != "SOURCE_MASK_UNCERTAIN" for x in value["source_mask_findings"]):
        return {"decision": "SOURCE_MASK_FAIL", "accepted": False, "retry": False}
    if value["placement_decision"] == "ACCEPT":
        return {"decision": "KEEP", "accepted": True, "retry": False}
    return {"decision": "RETRY", "accepted": False, "retry": True}


def _box(value):
    if isinstance(value, dict):
        for key in ("bbox_pixel", "object_bbox_pixel", "actual_bbox_pixel", "new_bbox_pixel"):
            if key in value:
                value = value[key]
                break
    if not isinstance(value, (list, tuple)) or len(value) != 4 or any(
            type(x) not in (int, float) or not math.isfinite(x) for x in value):
        raise ValueError("Previous boxes require four finite pixel coordinates")
    if value[0] >= value[2] or value[1] >= value[3]:
        raise ValueError("Empty previous box")
    return value


def validate_position(plan, geometry, previous_boxes=(), protected_mask=None):
    """Pure-Python fixed-size and excluded-location gate.

    Optional protected_mask is a canvas HxW boolean array/list. If geometry
    includes source_mask_crop (HxW), test exact foreground pixels; otherwise
    conservatively test its envelope. Final rendering rechecks the actual mask.
    """
    errors, box = [], None
    diagnostics = {}
    try:
        validate("plan", plan)
        if plan["destination_center_pixel"] is None:
            return {"valid": False, "errors": ["no_position"], "bbox_pixel": None}
        names = ("canvas_width", "canvas_height", "source_object_width_pixels", "source_object_height_pixels")
        if any(type(geometry.get(k)) is not int or geometry[k] <= 0 for k in names):
            raise ValueError("Frozen positive integer pixel dimensions required")
        cw, ch, sw, sh = (geometry[k] for k in names)
        import numpy as np
        from .rotation_geometry import rotate_mask
        source_mask = np.asarray(geometry.get("source_mask_crop",np.ones((sh,sw),dtype=bool)),dtype=bool)
        if source_mask.shape!=(sh,sw):
            raise ValueError("Foreground mask dimensions differ from frozen geometry")
        rotated = rotate_mask(source_mask,plan["rotation_degrees_clockwise"])
        h,w = map(int,rotated.shape)
        cx, cy = plan["destination_center_pixel"]
        x, y = round(cx - w / 2), round(cy - h / 2)
        box = [x, y, x + w, y + h]
        if not (0 <= x < x + w <= cw and 0 <= y < y + h <= ch):
            errors.append("fixed_size_object_outside_canvas")
        if "protected_original_bbox_pixel" in geometry:
            original = _box(geometry["protected_original_bbox_pixel"])
            overlap = max(0, min(box[2], original[2]) - max(box[0], original[0])) * max(
                0, min(box[3], original[3]) - max(box[1], original[1]))
            diagnostics["protected_bbox_intersection_area_pixels"] = overlap
            original_area = (original[2] - original[0]) * (original[3] - original[1])
            diagnostics["original_box_coverage_fraction"] = overlap / original_area
            diagnostics["new_box_coverage_fraction"] = overlap / (w * h)
            diagnostics["max_bbox_coverage_fraction_allowed"] = MAX_BBOX_OVERLAP_FRACTION
            if max(overlap / original_area, overlap / (w * h)) > MAX_BBOX_OVERLAP_FRACTION + 1e-12:
                errors.append("protected_original_bbox_overlap")
        for previous in previous_boxes:
            old = _box(previous)
            inter = max(0, min(box[2], old[2]) - max(box[0], old[0])) * max(
                0, min(box[3], old[3]) - max(box[1], old[1]))
            union = w * h + (old[2] - old[0]) * (old[3] - old[1]) - inter
            distance = math.hypot((box[0] + box[2] - old[0] - old[2]) / 2,
                                  (box[1] + box[3] - old[1] - old[3]) / 2)
            if inter / union >= .5 or distance < .5 * min(w, h):
                errors.append("previous_failed_location_reused")
                break
        if protected_mask is not None and "fixed_size_object_outside_canvas" not in errors:
            if len(protected_mask) != ch or any(len(row) != cw for row in protected_mask):
                raise ValueError("Protected mask must match the native canvas")
            overlap_pixels = sum(bool(protected_mask[y + dy][x + dx]) and bool(rotated[dy][dx])
                                 for dy in range(h) for dx in range(w))
            diagnostics["protected_foreground_overlap_pixels"] = overlap_pixels
            if overlap_pixels:
                errors.append("protected_original_overlap")
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        errors.append(str(exc))
    return {"valid": not errors, "errors": errors, "bbox_pixel": box, "diagnostics": diagnostics}
