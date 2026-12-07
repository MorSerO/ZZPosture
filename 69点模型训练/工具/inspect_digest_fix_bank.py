"""Capture saved label bytes read-only before and after a source-only patch."""
import json,sqlite3,sys
from contextlib import closing
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];LOCAL=BASE.parent/'本地教师标注';sys.path.insert(0,str(LOCAL/'code'))
from pose69train.teacher_protocol import coordinates_digest
def main():
    phase=sys.argv[1]
    with closing(sqlite3.connect((LOCAL/'work/data/index.sqlite').as_uri()+'?mode=ro',uri=True)) as db:
        counts={r[0]:r[1] for r in db.execute('SELECT teacher,COUNT(*) FROM pseudo GROUP BY teacher')}
        value={'date':'2026-11-16','label_counts':counts,'vitpose_h_coordinates_sha256':coordinates_digest(db,'vitpose-plus-h-133'),
            'teacher_runs':[list(r) for r in db.execute('SELECT * FROM teacher_runs ORDER BY teacher')]}
    path=BASE/'验收记录/image_digest_fix_2026-11-16_001'/('actual_bank_'+phase+'.json');path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');print(json.dumps(value))
if __name__=='__main__':main()
