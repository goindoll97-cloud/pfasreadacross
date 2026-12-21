from _common import *
p=argparse.ArgumentParser();p.add_argument('--retrain',action='store_true');a=p.parse_args()
for f in sorted((ROOT/'scripts').glob('0[1-9]_*.py')):
 args=['--retrain' if f.name.startswith(('04_','06_','07_')) else '--fresh'] if a.retrain else []
 subprocess.run([sys.executable,str(f),*args],check=True,cwd=ROOT)
