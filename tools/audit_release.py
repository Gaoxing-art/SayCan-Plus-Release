"""Offline minimum-release audit: sources, links and every lossless asset member."""
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile

REPO=Path(__file__).resolve().parents[1]


# Exact paper figures authorized for the README; all other media stay excluded.
DOCUMENTATION_IMAGES = {
    'assets/intentvideo_examples.png': '66edc777fafc6374cde4386ae950c632768dd669cc753db101b02396fef45efb',
    'assets/intentvideo_construction.png': 'c06d718bfc93d8d006583ef79a871b826f0264cb1d783d48c28ed96f25420115',
    'assets/saycan_method.png': '02c121771e28004e4d037e0f85f879f370b7b37c85d86475c03ef237166473e7',
    'assets/intentvideo_teaser.png': 'ca0bfd809468ee3aefc84bb2879d79692a5d096917f9bdce6e1535b3c5aa7a1a',
}

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def audit(root=REPO):
    root=Path(root).resolve()
    files=[p for p in root.rglob('*') if p.is_file() and not {'.git','__pycache__','.pytest_cache'}.intersection(p.parts)]
    for relative in ['data/training','data/annotations','data/reproduction','data/grpo',
                     'artifacts/release/datasets','artifacts/release/sources']:
        if (root/relative).exists():raise ValueError('Historical generated input remains: '+relative)
    links=0
    for p in files:
        if p.is_symlink():raise ValueError('Unexpected symlink: '+str(p))
        if p.suffix=='.py':
            text=p.read_text()
            ast.parse(text,filename=str(p))
            if p != Path(__file__).resolve() and (p.is_relative_to(root/'core') or p.is_relative_to(root/'tools')):
                if '/In-situation/' in text or re.search(r'/home/[^/\s]+/', text):
                    raise ValueError('Machine-specific runtime path: '+str(p))
        if p.suffix=='.json':json.loads(p.read_text())
        if p.suffix.lower() in {'.mp4','.mkv','.safetensors','.pt','.pth','.ckpt','.pem','.key','.png','.jpg','.jpeg'}:
            expected_image = DOCUMENTATION_IMAGES.get(p.relative_to(root).as_posix())
            if expected_image is None or sha(p) != expected_image:
                raise ValueError('Media/weights/credential file outside verified documentation figures: '+str(p))
        if p.name.startswith('.env') or '.ssh' in p.relative_to(root).parts:
            raise ValueError('Private environment material in tree')
        if p.suffix in {'.py','.md','.json','.txt','.csv'}:
            if re.search(r'\bhf_[A-Za-z0-9]{20,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b|-----BEGIN (?:OPENSSH |RSA )?PRIVATE KEY-----',p.read_text()):
                raise ValueError('Credential-like content in '+str(p))
        if p.suffix=='.md':
            targets=re.findall(r'\]\(([^)]+)\)',p.read_text())
            for target in targets:
                if '://' in target or target.startswith('#'):continue
                target=target.split('#')[0]
                if target and not (p.parent/target).resolve().is_file():
                    raise ValueError('Broken link '+str(p.relative_to(root))+': '+target)
                links+=1
    index=json.loads((root/'artifacts/release/index.json').read_text())
    if set(index['groups'])!={'runtime'}:raise ValueError('Only runtime sources belong in the repository; dataset files are downloaded from HF')
    for name in ['benchmark','provenance']:
        if (root/'artifacts/release'/name).exists():raise ValueError('Dataset archive duplicated in the code repository')
    if (root/'data/benchmark').exists():raise ValueError('Dataset metadata must be read from the HF download')
    verified={}
    for name,group in index['groups'].items():
        with tempfile.TemporaryFile() as joined:
            for part in group['parts']:
                p=root/part['path']
                if sha(p)!=part['sha256']:raise ValueError('Corrupt asset part')
                with p.open('rb') as stream:shutil.copyfileobj(stream,joined)
            joined.seek(0)
            if hashlib.file_digest(joined,'sha256').hexdigest()!=group['archive_sha256']:
                raise ValueError('Corrupt joined archive')
            joined.seek(0)
            expected={row['path']:row for row in group['manifest']}
            observed=set()
            with tarfile.open(fileobj=joined,mode='r:gz') as archive:
                for item in archive:
                    path=PurePosixPath(item.name)
                    if (not item.isfile() or path.is_absolute() or '..' in path.parts
                            or item.name in observed or item.name not in expected
                            or any(x in {'.git','.ssh','.env.local'} for x in path.parts)):
                        raise ValueError('Unexpected/unsafe asset member: '+item.name)
                    value=expected[item.name]
                    with archive.extractfile(item) as stream:
                        if item.size!=value['bytes'] or hashlib.file_digest(stream,'sha256').hexdigest()!=value['sha256']:
                            raise ValueError('Corrupt asset member: '+item.name)
                    observed.add(item.name)
            if observed!=set(expected):raise ValueError('Asset coverage differs')
            verified[name]=len(observed)
    return dict(status='PASS',files=len(files),links=links,asset_members=verified,
        generated_images_or_weights=False,old_training_or_target_tables=False,
        GPU_work=False,API_calls=0)


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
