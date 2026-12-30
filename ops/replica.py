"""One writer per tenant/project. Immutable SQLite backups and offline promotion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from urllib.parse import urlparse
import uuid

import boto3
from botocore.config import Config


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(path):
    with sqlite3.connect(path.as_uri()+'?mode=ro', uri=True) as db:
        if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise ValueError('SQLite integrity check failed')
        db.execute('SELECT id,dim,body FROM embeddings LIMIT 1')
    db.close()


def replicate(s3, bucket, root, name, action, version=None):
    if not re.fullmatch('[a-z0-9-]{1,64}-[1-9][0-9]{0,19}', name):
        raise ValueError('expected tenant-project')
    prefix = 'ampere/v1/'+name+'/'
    path = root.resolve()/(name+'.sqlite')
    if action == 'push' and not path.is_file():
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        backup = Path(tmp)/'snapshot.sqlite'
        if action == 'push':
            src = sqlite3.connect(path.as_uri()+'?mode=ro', uri=True)
            dst = sqlite3.connect(backup)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
            check(backup)
            rev = uuid.uuid4().hex
            s3.upload_file(str(backup), bucket, prefix+rev+'.sqlite')
            info = json.dumps(dict(name=name, version=rev, sha256=digest(backup))).encode()
            for key in (rev, 'latest'):
                s3.put_object(Bucket=bucket, Key=prefix+key+'.json', Body=info)
            return rev
        if version and not re.fullmatch('[a-f0-9]{32}', version):
            raise ValueError('invalid version')
        obj = s3.get_object(Bucket=bucket, Key=prefix+(version or 'latest')+'.json')
        manifest = json.loads(obj['Body'].read(4096))
        rev = manifest['version']
        if manifest['name'] != name or not re.fullmatch('[a-f0-9]{32}', rev) or (version and version != rev):
            raise ValueError('manifest mismatch')
        s3.download_file(bucket, prefix+rev+'.sqlite', str(backup))
        if digest(backup) != manifest['sha256']:
            raise ValueError('checksum mismatch')
        check(backup)
        if action == 'restore':
            # Hard link fails atomically if a destination already exists.
            if any(path.parent.glob(path.name+'-*')):
                raise FileExistsError('SQLite journal present')
            os.link(backup, path)
        elif action == 'pull':
            os.replace(backup, path.with_suffix('.standby'))
        else:
            raise ValueError('unknown operation')
        return rev


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['push','pull','restore'])
    p.add_argument('collection')
    p.add_argument('--root', type=Path, default=Path('collections'))
    p.add_argument('--version')
    p.add_argument('--interval', type=int, default=0)
    args = p.parse_args()
    if args.interval < 0 or (args.interval and args.action=='restore'):
        p.error('invalid interval')
    endpoint = os.environ['RUSTFS_ENDPOINT']
    url = urlparse(endpoint)
    if url.scheme != 'https' and not (url.scheme=='http' and url.hostname=='127.0.0.1'):
        p.error('HTTPS required except local tests')
    client = boto3.client('s3', endpoint_url=endpoint, region_name=os.getenv('AWS_REGION','us-east-1'),
                          config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
    while True:
        print(replicate(client, os.environ['RUSTFS_BUCKET'], args.root, args.collection, args.action, args.version), flush=True)
        if not args.interval:
            break
        time.sleep(args.interval)
