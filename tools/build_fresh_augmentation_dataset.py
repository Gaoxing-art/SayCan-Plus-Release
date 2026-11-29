"""Build image-SFT records from a completed fresh run's per-verifier manifest."""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    from core.augmentation.dataset import build, canonical_original_records
    from core.augmentation.protocol import ARMS, freeze, identity, read, sha, verify
    from core.augmentation.pipeline import load_prefix, load_stage
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--verifier', choices=ARMS)
    p.add_argument('--original-only', action='store_true', help='Export only this run original-image labels after Qwen naming; no augmentation/human phase needed')
    p.add_argument('--include-original-base', action='store_true', help='Add original-image labels built from this run raw candidates and freshly generated Qwen names')
    p.add_argument('--benchmark-build', type=Path, help='Current raw build: shared canonical representative frames and boxes for both SFT stages')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not a.original_only and a.verifier is None:
        p.error('--verifier is required unless --original-only is selected')
    if a.original_only and (a.verifier is not None or a.include_original_base):
        p.error('--original-only cannot be combined with verifier/augmentation merge')
    if (a.original_only or a.include_original_base) and a.benchmark_build is None:
        p.error('--benchmark-build is required to reconstruct the original SFT representatives')
    manifest = verify(a.run)
    if a.original_only:
        from core.augmentation.pipeline import load_media
        from core.augmentation.naming import load_names
        named, excluded = load_names(a.run, manifest, load_media(a.run))
        rows, canonical_audit = canonical_original_records(named, a.benchmark_build, naming_manifest=manifest)
        if a.output.exists():
            raise FileExistsError(a.output)
        freeze(a.output, rows)
        audit = dict(protocol_hash=manifest['protocol_hash'], records=len(rows), named_sources=len(named),
                     naming_excluded=len(excluded), name_source='this_run_Qwen27B', augmentation_scenes=0,
                     dataset_semantic_sha256=identity(rows), historical_names_used=False, canonical=canonical_audit)
        freeze(a.output.with_suffix('.audit.json'), audit)
        print(json.dumps(audit, indent=2))
        return
    prefix = load_prefix(a.run, manifest)
    arms = manifest['config']['active_verifiers']
    if a.verifier not in arms:
        raise ValueError('Verifier was not selected when this run was prepared')
    human_sha = None
    if 'human' in arms:
        from core.augmentation.human import load_decisions
        human_sha = identity(load_decisions(a.run, manifest, prefix))
    state = load_stage(a.run, 'state_verification', manifest, common_prefix_sha256=identity(prefix),
                       human_decisions_sha256=human_sha, active_verifiers=arms)
    completed = load_stage(a.run, 'COMPLETE', manifest, state_verification_sha256=identity(state), active_verifiers=arms)
    if completed['state_verification_sha256'] != identity(state):
        raise ValueError('Completed run belongs to different verifier inputs')
    accepted_file = a.run / 'accepted' / (a.verifier + '.json')
    accepted = read(accepted_file)
    if identity(accepted) != completed['accepted_sha256'][a.verifier] or len(accepted) != completed['accepted'][a.verifier]:
        raise ValueError('Accepted scene count differs')
    for case in accepted:
        if case['protocol_hash'] != manifest['protocol_hash'] or state['decisions'][case['case_id']][a.verifier]['decision'] != 'PASS':
            raise ValueError('Scene did not pass this verifier')
    base = None
    base_sha = None
    canonical_audit = None
    if a.include_original_base:
        from core.augmentation.pipeline import load_media
        from core.augmentation.naming import load_names
        media = load_media(a.run)
        named, _ = load_names(a.run, manifest, media)
        base, canonical_audit = canonical_original_records(named, a.benchmark_build, naming_manifest=manifest)
        base_sha = identity(base)
    rows, audit = build(accepted, base_records=base,
        base_slots=canonical_audit['base_slots'] if canonical_audit is not None else None,
        order='manifest' if a.verifier == 'human' else 'case_id')
    if a.output.exists():
        raise FileExistsError(a.output)
    freeze(a.output, rows)
    freeze(a.output.with_suffix('.audit.json'), dict(**audit, verifier=a.verifier,
        protocol_hash=manifest['protocol_hash'], accepted_manifest_sha256=sha(accepted_file),
        base_sha256=base_sha, canonical=canonical_audit))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
