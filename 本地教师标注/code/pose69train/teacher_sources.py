"""Durable deferred source failures without changing sample identities or dropping data."""
import json

class SourceFailures:
    def __init__(self,index,teacher):
        self.db=index.db;self.teacher=teacher
        self.db.execute('CREATE TABLE IF NOT EXISTS teacher_source_failures ('
            'teacher TEXT,id TEXT,details TEXT,attempts INTEGER,PRIMARY KEY(teacher,id))')
        self.db.execute('DELETE FROM teacher_source_failures WHERE teacher=? AND id IN (SELECT id FROM pseudo WHERE teacher=?)',(teacher,teacher))
        self.db.commit()
    def record(self,row,error):
        details={'sample_id':row['sample_id'],'source_family':row.get('source_family','custom'),**error.details()}
        self.db.execute('INSERT INTO teacher_source_failures VALUES (?,?,?,1) '
            'ON CONFLICT(teacher,id) DO UPDATE SET details=excluded.details,attempts=attempts+1',
            (self.teacher,row['sample_id'],json.dumps(details,separators=(',',':'))))
        return details
    def resolve(self,sample_id):self.db.execute('DELETE FROM teacher_source_failures WHERE teacher=? AND id=?',(self.teacher,sample_id))
    def count(self):return self.db.execute('SELECT COUNT(*) FROM teacher_source_failures WHERE teacher=?',(self.teacher,)).fetchone()[0]
    def rows(self):
        after=None
        while True:
            sql='SELECT s.id,s.payload FROM teacher_source_failures f JOIN samples s ON s.id=f.id WHERE f.teacher=?'
            params=[self.teacher]
            if after is not None:sql+=' AND s.id>?';params.append(after)
            cursor=self.db.execute(sql+' ORDER BY s.id LIMIT 128',params)
            try:chunk=cursor.fetchall()
            finally:cursor.close()
            if not chunk:return
            after=chunk[-1][0]
            for row in chunk:yield json.loads(row[1]),'image'
    def export(self,path):
        with path.open('w',encoding='utf-8') as stream:
            cursor=self.db.execute('SELECT details,attempts FROM teacher_source_failures WHERE teacher=? ORDER BY id',(self.teacher,))
            try:
                for details,attempts in cursor:stream.write(json.dumps({**json.loads(details),'failed_fetch_cycles':attempts})+'\n')
            finally:cursor.close()
