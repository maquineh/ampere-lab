from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
from moto import mock_aws
from replica import replicate, boto3

with mock_aws(), TemporaryDirectory() as tmp:
    s3=boto3.client('s3',region_name='us-east-1')
    bucket='ampere-test'
    s3.create_bucket(Bucket=bucket)
    path=Path(tmp)
    db=sqlite3.connect(path/'one-42.sqlite')
    db.execute('create table embeddings(id,dim,body)')
    db.execute("insert into embeddings values ('x',2,'{}')")
    db.commit()
    rev=replicate(s3,bucket,path,'one-42','push')
    db.close()
    assert replicate(s3,bucket,path,'one-42','pull')==rev
    assert (path/'one-42.standby').exists()
    dest=path/'restore'
    replicate(s3,bucket,dest,'one-42','restore',rev)
    with sqlite3.connect(dest/'one-42.sqlite') as copy:
        assert copy.execute('select id from embeddings').fetchone()==('x',)
    copy.close()
    try:
        replicate(s3,bucket,dest,'one-42','restore')
        raise AssertionError('overwrite')
    except FileExistsError:
        pass
    s3.put_object(Bucket=bucket,Key=f'ampere/v1/one-42/{rev}.sqlite',Body=b'bad')
    try:
        replicate(s3,bucket,path,'one-42','pull')
        raise AssertionError('corrupt backup accepted')
    except ValueError:
        pass
    from promote import promote
    (path/'one-42.sqlite').rename(path/'original.sqlite')
    assert promote(path/'one-42.standby')==path/'one-42.sqlite'
    print('PASS snapshot, replica, restore, overwrite refusal and corruption')
