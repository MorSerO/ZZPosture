"""Cross-check old/new SQLite cursor behavior using only the standard library."""
import ast,importlib.util,json,random,sqlite3
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
script=BASE/'release/fix_teacher_db_lock.py';spec=importlib.util.spec_from_file_location('patch_source',script);patcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(patcher)
current=(BASE/'训练程序/code/pose69train/data.py').read_text(encoding='utf-8');old=current.replace(patcher.NEW,patcher.OLD,1)

def execute(source,db_path):
    tree=ast.parse(source);index=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Index');rows=next(n for n in index.body if isinstance(n,ast.FunctionDef) and n.name=='rows')
    namespace={'random':random,'json':json};exec(compile(ast.Module(body=[rows],type_ignores=[]),'<stream-metadata>','exec'),namespace)
    db=sqlite3.connect(db_path);db.execute('PRAGMA journal_mode=WAL');db.executescript('CREATE TABLE samples(id TEXT,role TEXT,bucket INTEGER,gt INTEGER,payload TEXT);CREATE TABLE labels(id TEXT);')
    db.executemany('INSERT INTO samples VALUES (?,?,?,?,?)',[(str(n),'train',n%256,0,json.dumps({'sample_id':str(n)})) for n in range(4096)]);db.commit()
    holder=type('ReadFixture',(),{})();holder.db=db;iterator=namespace['rows'](holder,'train',shuffle=False);count=0;error=None
    try:
        for count,row in enumerate(iterator,1):
            db.execute('INSERT INTO labels VALUES (?)',(row['sample_id'],))
            if count%100==0:db.commit();db.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchall()
        db.commit()
    except sqlite3.OperationalError as exc:error=str(exc)
    finally:iterator.close();db.close()
    return {'processed':count,'error':error}

def main():
    for n in range(1,1000):
        folder=BASE/'.cache'/f'stdlib_label_lock_{n:03d}'
        try:folder.mkdir();break
        except FileExistsError:continue
    before=execute(old,folder/'before.sqlite');after=execute(current,folder/'after.sqlite')
    assert before['error']=='database table is locked' and after['error'] is None and after['processed']==4096
    value={'date':'2026-11-13','state':'passed','sqlite_version':sqlite3.sqlite_version,'before':before,'after':after,'model_or_environment_install_executed':False}
    path=BASE/'验收记录/db_lock_patch_2026-11-13/linux_sqlite_probe.json';path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');print(json.dumps(value),flush=True)
if __name__=='__main__':main()
