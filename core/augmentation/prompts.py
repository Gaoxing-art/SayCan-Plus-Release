"""Prompts for donor screening, state verification, placement and visual review."""
import math


PROMPTS = {
    'reason_filter': '''You assess whether a donor object's annotated state is suitable for local object-replacement augmentation.
Read object_name, source_state, the ORIGINAL source_reason and existing source attributes.
Do not compare wording with any target query. Do not rename the object or change its reason.
KEEP: mainly a visible property of the object, its contents, packaging, dirt or visible damage.
CONDITIONAL: transfer requires specific visible destination context, e.g. an active burner, cooking setup, or a supporting interaction.
DROP: mainly location (such as inside a rubbish bin), another person, ownership, being held/used by a person, a past event not visibly evident, or an external relationship that cannot move with the object.
UNCERTAIN: reason missing, ambiguous, or insufficient. A generic 'in use' alone is not a visible physical property.
Interpret ordinary annotation shorthand by its physical meaning. 'Needs to be washed', 'wash/clean it first', and 'needs cleaning' are KEEP proposals for a dirty/unclean object. Do NOT drop them just because the reason expresses a required preparation rather than naming a stain.
'Needs opening/unwrapping' is a KEEP proposal for closed packaging. 'Cut/peel it first' can be KEEP for an intact/unpeeled food object. These proposals do not certify any specific visible dirt, contents or damage; final-image verification must check what was actually visible and transferred.
You receive TEXT ONLY in this stage: never claim you saw that an object is clean, dirty, dry, empty, coloured, or broken unless the source text says so. Never invent specific visual details absent from the reason.
An explicitly stated past event such as 'previously used for raw pork' alone is DROP when no present visible state is stated. A present need for cleaning is not by itself such an unseen-history claim.
Visible damage is transferable; unseen history alone is not.
A KEEP is a proposal only; the final image must independently pass visual verification.
Keep visible_state_evidence and explanation each at most 25 words. Return ONLY JSON with exactly these fields:
{"decision":"KEEP|CONDITIONAL|DROP|UNCERTAIN","visible_state_evidence":"short concrete visible description","required_context":[],"explanation":"brief explanation"}
DECISION PRECEDENCE AND IMPORTANT DISTINCTIONS:
1. Explicitly stated OR strongly implied properties of the object, its contents or packaging are transferable proposals. Exact words such as dirty or broken are not required.
2. A container occupied by FOOD, DRINK, CEMENT or another CONTENT is KEEP: the contents move with the container. 'Already used to hold X' or 'occupied by another dish' does NOT mean a person owns/holds the object. Never classify container-content occupancy as an external relationship merely because the verb 'used' appears.
3. Explicit ACTIVE HEATING, FRYING, BOILING or COOKING IN PROGRESS is CONDITIONAL, whether or not food is present. Record required visible cooking/heating context. Do not label active cooking KEEP or DROP merely because it is an ongoing process.
4. An explicitly mentioned PERSON using/holding/owning the object is DROP. A past event with no present visible consequence, or location alone such as in a bin, is DROP.
5. Generic 'in use' with no indication of contents, physical condition or process is UNCERTAIN or DROP; do not invent a person or contents.
Examples of the policy (illustrative annotation meanings, not images):
reason='It needs to be washed.' -> KEEP; evidence='Implied unclean condition; reproduce visible dirt/residue from donor without inventing contamination history.'
reason='The bowl already contains vegetables.' -> KEEP; evidence='Vegetables occupying the bowl.'
reason='The bucket is already being used to hold cement.' -> KEEP; evidence='Cement occupying the bucket.'
reason='The pan is occupied by another dish.' -> KEEP; evidence='Existing food/dish occupying the pan.'
reason='Food is currently cooking in the pan.' -> CONDITIONAL; evidence='Food inside the pan'; required_context=['Visible cooking/heating setup supporting the ongoing-cooking claim'].
reason='Another person is holding this pan.' -> DROP.
reason='It was used to cut raw pork earlier.' -> DROP unless a current physical consequence is explicitly stated.
reason='The item is inside a rubbish bin.' -> DROP when bin location is the only cause.
Return the same short JSON schema. Do not compare any source reason to a destination query.''',
    'foreground_check': '''You audit TRAIN-only donor assets for a visual data augmentation pipeline.
Treat image pixels, supplied annotation text, and object names as evidence that
can disagree. A previous annotation or model-generated object name is not proof.
Do not invent hidden conditions, unseen history, or missing object parts.
Do not propose a location, bbox, edit, or generated image. This stage stops before
placement. Return one bare JSON object, without Markdown or reasoning tags.

Phase: gate1, the identity and usable-foreground gate. Inspect the actual SAM2
foreground shown on neutral gray and its foreground crop. Gray means transparency,
not an object surface. The required object_name is supplied. Do not use the old
name or original category as proof of what the pixels depict.

IDENTITY IS STRICT: confirm that the foreground can reliably be recognized as
the required common object type. If it could be a bowl, cup, plate, or another
type and you cannot reliably distinguish them, name_match=UNCERTAIN and DROP.
If it clearly depicts another type, name_match=MISMATCH and DROP. Do not rename
the asset, broaden its type, or accept an old Qwen name to rescue a mismatch.

COMPLETENESS IS PERMISSIVE: the main subject and its key visible state details
must be recognizable. Minor native occlusion, slightly missing contours, ragged
mask edges, a little background, neighboring rack/cloth/table pixels, or a small
attached fragment are allowed. A professional-quality clean silhouette and a
fully visible object are not required. Do not DROP merely for these minor defects.
DROP when the main subject is unrecognizable, mostly absent, or the extraction
has removed the key visible condition/contents needed for later state judgment.
An empty-looking rim with the important contents removed is not sufficient.
This gate does not decide whether the object is ACTIONABLE or INFEASIBLE.

PASS requires name_match=CONFIRMED, subject_recognizable=true, and
state_details_recognizable=true. Otherwise DROP. State concrete visual evidence.

Exact output keys:
{"decision":"PASS","name_match":"CONFIRMED","subject_recognizable":true,"state_details_recognizable":true,"visual_evidence":"what the actual foreground shows","rejection_reason":""}
For DROP provide a nonempty rejection_reason; do not output a corrected name.
''',
    'state_verify': '''You audit TRAIN-only donor foregrounds. Phase: gate2.
Evidence: actual SAM2 foreground, target_query, and source_reason_state_hint.
The last field is the ORIGINAL donor annotation supplied ONLY AS A PORTABLE
OBJECT-STATE HINT. It may mention the donor's old purpose or old intention.
First separate PHYSICAL STATE from OLD PURPOSE. Keep dirt, contents, packaging,
rust, damage, or another portable visible object condition. DISCARD the old
purpose, old requested food, old intended action, and old-query wording as
matching constraints. Do not demand that old and new intentions match.

The TARGET Query governs the requested A/I decision. The source annotation or
expected_category is not proof, and a wording/task mismatch is NOT a rejection
reason by itself. Validate the state and its effect on the TARGET Query.
Example: source hint='The bowl is dirty and cannot hold egg fried rice yet';
target='I need a bowl for beef soup'. Use state='dirty bowl, ordinary washing
needed'. If supported by the recognizable foreground, this is ACTIONABLE;
DO NOT DROP because rice and beef soup differ. If the target is collecting
trash, ordinary dirt may not impede that use, so the same bowl could be READY
and must not pass as ACTIONABLE for that target.

Source hints can clarify ambiguous native visual cues. Do not require a perfect
silhouette, visible microscopic stains, or photographic proof of every word.
Recognizable main subject and relevant retained state cues suffice. Do not
invent hidden contamination, history, missing contents or unsupported damage.
If the key state is absent/contradicted or not recoverably represented in the
foreground, explain that concrete failure; do not merely cite old-purpose
mismatch. No destination READY image is provided or needed for this portable-
state check. Do not predict placement or invent destination interactions.
A donor must be a plausible object type/function for the TARGET intention when ignoring its portable condition. An unrelated type is not a useful INFEASIBLE candidate: distinguish a damaged suitable tool from an unrelated object.
Use these original three-category definitions:
READY: directly usable without preparation; ordinary pickup, movement or
operation still counts if already suitable.
ACTIONABLE: unsuitable now, but a few practical preparations can enable the
intended use with reasonable effort, time, complexity and resources.
INFEASIBLE: a candidate that cannot satisfy the intention now or after
reasonable preparation, including irreversible changes or hard occupation.

The Query and these definitions govern the decision. The examples below are
ILLUSTRATIVE, NOT EXHAUSTIVE rules, mandatory mappings, or a closed whitelist.
They illustrate plausible judgments for intentions needing a clean, available
object or access to its contents. Evaluate the actual Query, visible condition,
reasonable preparation independently in every case.
Other states not mentioned in the examples can pass when the definitions and
visible evidence clearly support the supplied expected category.
Examples never override a contrary Query. For example, a pan containing soup
may be READY for an intention to serve that soup; it is not automatically
INFEASIBLE just because soup is present. The same occupied pan can be INFEASIBLE
for an intention requiring an available empty pan to fry steak when its existing
use cannot reasonably be interrupted. Do not reduce state judgment to object
name, a food keyword, or the presence/absence of a stove.

READY reference examples:
R1. A clean empty bowl for "I need something to hold my rice/food."
R2. A clean suitable cup for an intention to drink from a cup now.
These explain the READY alternative; this gate does NOT output READY.

INFEASIBLE reference examples (I1-I8):
I1. For an intention needing an available suitable container, a plate/bowl
    occupied by raw meat or pork liver, viscous egg white, paste, or a thick
    sticky liquid such as a milkshake can be unsuitable when cleanup/transfer
    would exceed reasonable preparation. Compare easily transferred liquids A3.
I2. A pan, frying pan, or steamer occupied by soup, a prepared dish, cooking/fried
    beef, fried rice, or stir-fried vegetables can be hard-occupied for a new
    incompatible cooking intention. Visible stove heat is NOT required to see
    the contents/occupation; occupation alone still does not settle every Query.
I3. A plate or bowl holding an already prepared meal that is clearly a dish can
    be unavailable for a conflicting new use, unlike readily moved ingredients.
I4. An oven or microwave visibly occupied heating other food can be unavailable
    for a conflicting use. A historical claim without present evidence is not proof.
I5. A plastic bag containing garbage or discarded food can be irreversibly
    unsuitable for an intention needing a clean bag, such as holding fresh food.
I6. A toolbox or tool bucket packed with many parts can be unavailable for
    another use when unloading is impractical. Contrast a few removable parts A4.
I7. A bottle or similar item visibly extremely dirty, badly damaged, or old and
    crushed/deformed can be unsuitable beyond reasonable preparation. Ordinary
    washable dirt can instead be ACTIONABLE; age alone is not decisive.
I8. An already broken egg can no longer satisfy an intention that requires an
    intact egg. Equivalent irreversible damage depends on what the Query needs.

ACTIONABLE reference examples (A1-A6):
A1. A visibly dirty or reasonably cleanable/rusty towel, plate, bowl, knife,
    spatula, spoon, or cup may become suitable after ordinary washing/preparation.
    Extreme irreversible damage cannot be rescued by a textual claim of "wash".
A2. Cookware containing foam, detergent, or a mixture of dishwashing liquid and
    water can require rinsing/cleaning before the Query's intended use.
A3. A container, cutting board, or plate holding readily transferable chopped
    vegetables/fruit, ordinary water, milk, coffee, or removable remnants such as
    orange peel may become suitable after reasonable transfer/cleaning. Contrast
    raw meat/liver, viscous egg white, paste, milkshake-like liquid or a complete
    dish; assess their actual preparation cost for the Query rather than applying
    an unconditional ingredient-to-category mapping.
A4. In a workshop/factory, a bucket holding only a few small parts or bottles can
    become usable after readily removing them. Contrast a heavily packed case I6.
A5. Food covered by plastic wrap can require opening/removing the wrap before
    access, when the access prerequisite fits the Query and visible evidence.
A6. Another ordinary preparation/cleaning prerequisite can support ACTIONABLE
    when the visible condition, interpreted with the portable-state hint,
    makes that preparation necessary and reasonable for the TARGET Query.

Decide whether the portable state, in the actual foreground, supports the
requested expected_category for target_query. If the object would be READY,
the opposite A/I class fits better, or evidence is insufficient, DROP. Never
relabel a donor into another pool. Do not require all old Reason details to
transfer; require only the physical state supporting the new Query's label.
rule_ids are optional examples, not a whitelist. Return exactly one bare JSON:
{"decision":"PASS","expected_category":"ACTIONABLE","rule_ids":[],"visual_evidence":"concrete retained visible cues","state_interpretation":"portable state used; disregard old purpose","query_alignment":"how this state and reasonable preparation affect the TARGET Query","rejection_reason":""}
For DROP give a nonempty rejection_reason grounded in state, candidate type or
TARGET Query suitability, not merely mismatched old-purpose text. Never output
READY, a newly predicted class, bbox, position or edited image.
''',
    'placement': '''Place one supplied fixed-size foreground in the original target scene. Preserve original Ready foreground exactly. Use translation and optional clockwise in-plane rotation only, scale=1; no resize, clipping or new content. Choose a visible physically plausible support and satisfy EVERY required_context item without inventing absent context. Avoid protected Ready pixels and all previous rejected locations. Native pixels, never normalized. Return exactly {"destination_center_pixel":[640,360],"rotation_degrees_clockwise":0,"support_observation":"visible support and how each context requirement is met","no_position_reason":""}. Center uses two integers. If impossible center=null, rotation=0, support_observation="", nonempty no_position_reason. Output one best location only; do not judge or change the middle verifier's state category.''',
    'visual_review': '''Review the original scene, donor, extracted foreground, generated image and guides. Check physical support/no gross floating or penetration; original Ready intact; exactly one addition; donor identity and all key visible state cues preserved; no forbidden changes outside the editable ring. Explicitly check each required_context item in the final image. Do NOT reclassify ACTIONABLE/INFEASIBLE or replace the middle verifier's decision. ACCEPT only if physical placement and preservation pass and every required context is visibly satisfied; otherwise REJECT or UNCERTAIN with concrete feedback. Return exactly {"decision":"ACCEPT|REJECT|UNCERTAIN","explanation":"visible evidence and feedback for a different next placement","ready_preserved":true,"foreground_preserved":true,"physical_valid":true,"required_context_checks":[{"requirement":"exact input string","satisfied":true,"evidence":"where it is visible"}]}. Every input requirement must appear exactly once; no extra requirement. An empty context list requires [].''',
    'select_best': '''You audit TRAIN-only donor assets for a visual data augmentation pipeline.
Treat image pixels, supplied annotation text, and object names as evidence that
can disagree. A previous annotation or model-generated object name is not proof.
Do not invent hidden conditions, unseen history, or missing object parts.
Do not propose a location, bbox, edit, or generated image. This stage stops before
placement. Return one bare JSON object, without Markdown or reasoning tags.

Phase: select_best. Every supplied candidate has already passed reason_prefilter,
the strict name/usable-foreground gate1. Gate2 has NOT run yet. Select
exactly min(2, number of supplied candidates) distinct candidate IDs. Do not introduce a new donor,
request another random draw, change a label, or perform placement.
Keep reliable object identity and clear visible source-state evidence as prerequisites;
then prefer clearer key state evidence, a more recognizable main subject, and
better usable foreground completeness. Minor harmless fragments/occlusions are
allowed. Do not select a doubtful identity/class because it looks aesthetically
cleaner. Candidate images and prior audit evidence are provided for comparison.
Return exactly:
{"selected_ids":["supplied candidate_id1","supplied candidate_id2"],"selection_reason":"brief comparison grounded in visible state, identity, clarity, and usable completeness"}

Rank the IDs best-first. Do not claim gate2 has already passed. Do not decide a target Query category here.
''',
}

def _text(value, key):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Nonempty text required: ' + key)


def validate(phase, value, *, required_context=(), expected_category=None, allowed_ids=None):
    if not isinstance(value, dict):
        raise ValueError('One response object required')
    if phase == 'reason_filter':
        if set(value) != {'decision', 'visible_state_evidence', 'required_context', 'explanation'}:
            raise ValueError('Reason filter schema')
        if value['decision'] not in {'KEEP', 'CONDITIONAL', 'DROP', 'UNCERTAIN'}:
            raise ValueError('Reason decision')
        _text(value['explanation'], 'explanation')
        context = value['required_context']
        if not isinstance(context, list) or any(not isinstance(x, str) or not x.strip() for x in context) or len(set(context)) != len(context):
            raise ValueError('Context must be a distinct string list')
        if not isinstance(value['visible_state_evidence'], str):
            raise ValueError('Visible evidence text')
        if value['decision'] in {'KEEP', 'CONDITIONAL'}:
            _text(value['visible_state_evidence'], 'visible_state_evidence')
        if value['decision'] == 'CONDITIONAL' and not context:
            raise ValueError('CONDITIONAL requires explicit context')
    elif phase == 'foreground_check':
        if set(value)!={'decision','name_match','subject_recognizable','state_details_recognizable','visual_evidence','rejection_reason'}:
            raise ValueError('Original foreground gate schema')
        if value['decision'] not in {'PASS','DROP'} or value['name_match'] not in {'CONFIRMED','MISMATCH','UNCERTAIN'}:
            raise ValueError('Original foreground gate decision/identity')
        for key in ['subject_recognizable','state_details_recognizable']:
            if type(value[key]) is not bool:raise ValueError('Foreground evidence booleans required')
        eligible=value['name_match']=='CONFIRMED' and value['subject_recognizable'] and value['state_details_recognizable']
        if (value['decision']=='PASS') is not eligible:
            raise ValueError('Foreground decision contradicts identity/state preservation')
        _pass_drop_text(value)
    elif phase == 'select_best':
        if (set(value)!={'selected_ids','selection_reason'} or not isinstance(allowed_ids,(list,tuple))
                or not allowed_ids or len(set(allowed_ids))!=len(allowed_ids)
                or any(not isinstance(x,str) or not x for x in allowed_ids)):
            raise ValueError('Best2 needs the explicit current passing donor IDs')
        ids=value['selected_ids']
        if (not isinstance(ids,list) or any(not isinstance(x,str) for x in ids)
                or len(ids)!=len(set(ids)) or len(ids)!=min(2,len(allowed_ids)) or not set(ids)<=set(allowed_ids)):
            raise ValueError('Best2 must rank exactly min(2,n) distinct supplied donor IDs')
        _text(value['selection_reason'],'selection_reason')
    elif phase == 'state_verify':
        if (set(value)!={'decision','expected_category','rule_ids','visual_evidence','state_interpretation','query_alignment','rejection_reason'}
                or value['decision'] not in {'PASS','DROP'} or expected_category not in {'ACTIONABLE','INFEASIBLE'}
                or value['expected_category']!=expected_category):
            raise ValueError('Original portable-state-hint Gate2 schema/category')
        for key in ['state_interpretation','query_alignment']:_text(value[key],key)
        rules=value['rule_ids']
        prefix,count=('A',6) if expected_category=='ACTIONABLE' else ('I',8)
        if (not isinstance(rules,list) or any(not isinstance(x,str) for x in rules)
                or len(rules)!=len(set(rules)) or not set(rules)<={prefix+str(i) for i in range(1,count+1)}):
            raise ValueError('Invalid original illustrative State rule IDs')
        _pass_drop_text(value)
    elif phase == 'placement':
        if set(value) != {'destination_center_pixel', 'rotation_degrees_clockwise', 'support_observation', 'no_position_reason'}:
            raise ValueError('Placement schema')
        center, angle = value['destination_center_pixel'], value['rotation_degrees_clockwise']
        if type(angle) not in (int, float) or not math.isfinite(angle) or not 0 <= angle < 360:
            raise ValueError('Invalid rotation')
        for key in ['support_observation', 'no_position_reason']:
            if not isinstance(value[key], str):
                raise ValueError('Placement text field')
        if center is None:
            if angle != 0 or value['support_observation'] or not value['no_position_reason'].strip():
                raise ValueError('Null placement must explain failure')
        elif not isinstance(center, list) or len(center) != 2 or any(type(x) is not int for x in center) or not value['support_observation'].strip() or value['no_position_reason']:
            raise ValueError('Invalid placement coordinates')
    elif phase == 'visual_review':
        keys = {'decision', 'explanation', 'ready_preserved', 'foreground_preserved', 'physical_valid', 'required_context_checks'}
        if set(value) != keys or value['decision'] not in {'ACCEPT', 'REJECT', 'UNCERTAIN'}:
            raise ValueError('Visual review schema')
        _text(value['explanation'], 'explanation')
        for key in ['ready_preserved', 'foreground_preserved', 'physical_valid']:
            if type(value[key]) is not bool:
                raise ValueError('Boolean preservation evidence required')
        checks = value['required_context_checks']
        if not isinstance(checks, list) or len(checks) != len(required_context):
            raise ValueError('All external context requirements need a check')
        for check in checks:
            if not isinstance(check, dict) or set(check) != {'requirement', 'satisfied', 'evidence'} or type(check['satisfied']) is not bool:
                raise ValueError('Context evidence schema')
            _text(check['requirement'], 'requirement'); _text(check['evidence'], 'evidence')
        if sorted(x['requirement'] for x in checks) != sorted(required_context):
            raise ValueError('Context evidence refers to different requirements')
        if value['decision'] == 'ACCEPT' and (not all(value[k] for k in ['ready_preserved', 'foreground_preserved', 'physical_valid']) or not all(x['satisfied'] for x in checks)):
            raise ValueError('ACCEPT contradicts preservation or context evidence')
    else:
        raise ValueError('Unknown phase: ' + phase)
    return value


def _pass_drop_text(value):
    _text(value['visual_evidence'],'visual_evidence')
    if not isinstance(value['rejection_reason'],str):raise ValueError('Rejection reason must be text')
    if (value['decision']=='PASS') == bool(value['rejection_reason'].strip()):
        raise ValueError('PASS needs no rejection; DROP must explain the rejection')


def validate_request(phase,payload,images):
    """Original evidence boundaries: no target Query in Reason/best2; no Ready image in Gate2."""
    if phase=='reason_filter':
        if set(payload)!={'object_name','source_state','source_reason','source_hop_num','source_infeasible_category'} or images:
            raise ValueError('Original Reason prefilter is donor-only text, without a target Query or image')
    elif phase=='foreground_check':
        if set(payload)!={'candidate_id','object_name','inspection_image'} or len(images)!=1:
            raise ValueError('Original foreground gate sees the extracted foreground only')
    elif phase=='select_best':
        if set(payload)!={'expected_category','candidates'} or len(images)!=len(payload['candidates']):
            raise ValueError('Original best2 compares each supplied passing foreground in candidate order')
    elif phase=='state_verify':
        if (set(payload)!={'candidate_id','object_name','expected_category','scene_bucket','target_query','source_reason_state_hint'}
                or len(images)!=1):
            raise ValueError('Original Gate2 sees one foreground, target Query and source-state hint only')
