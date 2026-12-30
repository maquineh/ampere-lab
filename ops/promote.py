"""Promote a local verified standby with the server and pull job stopped."""
import argparse
import os
from pathlib import Path
from replica import check

def promote(standby):
    standby=standby.resolve()
    if standby.suffix!='.standby':
        raise ValueError('expected .standby file')
    target=standby.with_suffix('.sqlite')
    if any(target.parent.glob(target.name+'-*')):
        raise FileExistsError('SQLite journal present')
    check(standby)
    os.link(standby,target)
    standby.unlink()
    return target

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('standby',type=Path)
    print(promote(parser.parse_args().standby))
