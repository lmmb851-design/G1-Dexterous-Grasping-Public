"""Recompute legacy Y3/Y4 only where extra 2-second-slip gate changed eligibility."""
from run import *

def main():
    search=read(OUT/'SEARCH.csv');repeat_rows=read(OUT/'REPEAT.csv')
    jobs=[(r['object_id'],int(r['trial']),json.loads(r['parameters'])) for r in search if r['Y2']=='1' and r['full_hold2']=='0']
    jobs2=[(r['object_id'],int(r['scene']),json.loads(r['reference']),r['mode']) for r in repeat_rows if r['Y2']=='1' and r['full_hold2']=='0']
    with Pool(8) as pool:
        corrected1=pool.map(search_job,jobs)
        corrected2=pool.map(repetition_job,jobs2)
    for rows,corrected,keys,name in [(search,corrected1,('object_id','trial'),'SEARCH.csv'),(repeat_rows,corrected2,('object_id','scene','mode'),'REPEAT.csv')]:
        if rows is search:
            old={tuple(r[k] for k in keys):r for r in rows}
            for r in corrected:
                key=tuple(str(r[k]) for k in keys)
                assert str(r['Y2'])==old[key]['Y2'] and str(r['full_hold2'])==old[key]['full_hold2']
        else:
            old={tuple(r[k] for k in keys):r for r in rows}
            for r in corrected:
                key=tuple(str(r[k]) for k in keys)
                assert str(r['Y2'])==old[key]['Y2'] and str(r['full_hold2'])==old[key]['full_hold2']
        updates={tuple(str(r[k]) for k in keys):r for r in corrected}
        for r in rows:
            key=tuple(r[k] for k in keys)
            r['Y3_initial_stricter']=r['Y3'];r['Y4_initial_stricter']=r['Y4']
            if key in updates:
                n=updates[key]
                for q in ('Y3','Y4','reason','full_action','deep_any'):r[q]=n.get(q,'')
                r['label_replayed']=1
            else:
                r['full_action']=int(r['Y4']=='1' and r['full_hold2']=='1')
                r['label_replayed']=0
        write(OUT/name,rows)
        print(name,'relabelled',len(corrected))
if __name__=='__main__':main()
