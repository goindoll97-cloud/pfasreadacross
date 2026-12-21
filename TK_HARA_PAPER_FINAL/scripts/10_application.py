from _common import *
p=argparse.ArgumentParser();p.add_argument('--serve',action='store_true');p.add_argument('--smiles');p.add_argument('--ec50',default='');p.add_argument('--batch');p.add_argument('--out',default=str(ROOT/'reproduced/application_report.json'));a=p.parse_args();Path(a.out).parent.mkdir(parents=True,exist_ok=True)
if a.serve:run('tk_hara.py','--data',DATA,'--serve')
elif a.batch:run('tk_hara.py','--data',DATA,'--batch',a.batch,'--out',a.out)
elif a.smiles:run('tk_hara.py','--data',DATA,'--smiles',a.smiles,'--ec50',a.ec50,'--out',a.out)
else:p.error('specify --serve, --batch or --smiles')
