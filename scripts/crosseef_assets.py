"""Verify or sync Cross-EEF SAPIEN simulation assets with Hugging Face Hub.

Examples:
    # Verify local bundled assets against native/SHA256SUMS.json
    python scripts/crosseef_assets.py verify

    # Upload native/assets/ to a Hugging Face dataset repo (requires HF login/token)
    python scripts/crosseef_assets.py upload --repo-id wny24/codl-crosseef-assets

    # Download native/assets/ from a Hugging Face dataset repo and verify checksums
    python scripts/crosseef_assets.py download --repo-id wny24/codl-crosseef-assets
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / 'uni_robot_agent' / 'integrations' / 'crosseef' / 'native'
ASSETS_DIR = NATIVE_DIR / 'assets'
MANIFEST_PATH = NATIVE_DIR / 'SHA256SUMS.json'


def _load_asset_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, str]:
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    return {k: v for k, v in manifest.items() if k.startswith('assets/')}


def verify_assets(native_dir: Path = NATIVE_DIR) -> tuple[int, int]:
    """Verify all asset entries in SHA256SUMS.json; return (file_count, total_bytes)."""
    manifest = _load_asset_manifest(native_dir / 'SHA256SUMS.json')
    missing: list[str] = []
    mismatched: list[str] = []
    total_bytes = 0

    for rel_path, expected_sha in manifest.items():
        path = native_dir / rel_path
        if not path.is_file() or path.is_symlink():
            missing.append(rel_path)
            continue
        raw = path.read_bytes()
        total_bytes += len(raw)
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha:
            mismatched.append(rel_path)

    if missing or mismatched:
        if missing:
            print(f'Missing {len(missing)} asset file(s), e.g.: {missing[:5]}', file=sys.stderr)
        if mismatched:
            print(f'Checksum mismatch on {len(mismatched)} asset file(s), e.g.: {mismatched[:5]}', file=sys.stderr)
        raise SystemExit(1)

    return len(manifest), total_bytes


def upload_assets(repo_id: str, revision: str, private: bool) -> None:
    """Upload native/assets/ and SHA256SUMS.json to a Hugging Face dataset repo."""
    count, total_bytes = verify_assets()
    print(f'Verified {count} local asset files ({total_bytes / (1024 * 1024):.1f} MiB) before upload.')

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type='dataset', private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(ASSETS_DIR),
        path_in_repo='assets',
        repo_id=repo_id,
        repo_type='dataset',
        revision=revision,
        commit_message='Upload Cross-EEF SAPIEN assets',
    )
    api.upload_file(
        path_or_fileobj=str(MANIFEST_PATH),
        path_in_repo='SHA256SUMS.json',
        repo_id=repo_id,
        repo_type='dataset',
        revision=revision,
        commit_message='Upload Cross-EEF asset manifest',
    )
    print(f'Uploaded assets to https://huggingface.co/datasets/{repo_id} (revision: {revision})')


def download_assets(repo_id: str, revision: str) -> None:
    """Download assets/ from a Hugging Face dataset repo into native/assets/ and verify."""
    from huggingface_hub import snapshot_download

    NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type='dataset',
        revision=revision,
        allow_patterns=['assets/**'],
        local_dir=str(NATIVE_DIR),
    )
    count, total_bytes = verify_assets()
    print(f'Downloaded and verified {count} asset files ({total_bytes / (1024 * 1024):.1f} MiB) in {ASSETS_DIR}')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    sub.add_parser('verify', help='Verify local native/assets/ against SHA256SUMS.json')

    up = sub.add_parser('upload', help='Upload native/assets/ to a Hugging Face Hub dataset repo')
    up.add_argument('--repo-id', required=True, help='Target HF dataset repo ID, e.g. wny24/codl-crosseef-assets')
    up.add_argument('--revision', default='main', help='Target branch/revision (default: main)')
    up.add_argument('--private', action='store_true', help='Create repo as private if it does not exist')

    down = sub.add_parser('download', help='Download native/assets/ from a Hugging Face Hub dataset repo')
    down.add_argument('--repo-id', required=True, help='Source HF dataset repo ID, e.g. wny24/codl-crosseef-assets')
    down.add_argument('--revision', default='main', help='Source branch/revision/tag (default: main)')

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == 'verify':
        count, total_bytes = verify_assets()
        print(f'OK: verified {count} asset files ({total_bytes / (1024 * 1024):.1f} MiB) in {ASSETS_DIR}')
    elif args.command == 'upload':
        upload_assets(args.repo_id, args.revision, args.private)
    elif args.command == 'download':
        download_assets(args.repo_id, args.revision)


if __name__ == '__main__':
    main()
