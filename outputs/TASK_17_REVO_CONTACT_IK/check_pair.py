from pathlib import Path
exec(compile(Path(__file__).with_name("run.py").read_text().split("if __name__==")[0],str(Path(__file__).with_name("run.py")),"exec"))
cfg=json.loads((out/'TARGETS_AND_POSES.json').read_text())
jobs=[(f"{c['angle_shift_deg']}_fit",'G1',c['contact_pose']) for c in cfg['candidates']]
with Pool(5) as p: rows=p.map(run_trial,jobs)
b.write(out/'G1_FIT.csv',rows)
for r in rows:print(r)
