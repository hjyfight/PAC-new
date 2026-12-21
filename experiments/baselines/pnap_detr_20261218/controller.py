"""Complete evaluation and reporting after an authorized PNAP-DETR training stage."""
import argparse,subprocess,time
from pathlib import Path
from common import ROOT,RUN,read,sha,write

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--stage',choices=['ten','full'],required=True)
args=parser.parse_args()
source=RUN/('replay_e010' if args.stage=='ten' else 'whitebox')
marker=source/('replay_complete.json' if args.stage=='ten' else 'train_complete.json')
while not marker.exists():time.sleep(10)
result=read(marker);epochs=10 if args.stage=='ten' else 500
assert result['passed'] and result['epochs']==epochs and result['steps']==epochs*77 and not result['smoke']
write(source/'snapshot.json',{'passed':True,'training_epochs':epochs,'training_steps':epochs*77,'formal_training_complete':epochs==500,
                            'best_sha256':sha(source/'patches/best.pt'),'final_sha256':sha(source/'patches/final.pt'),
                            'selection':'best by training loss; final at last training epoch'})
python='/datacc05/huotianlin/miniconda3/envs/pac/bin/python'
commands=[
    [python,str(RUN/'evaluate.py'),'--mode','whitebox','--snapshot',str(source),'--device','cuda:5'],
    [python,str(RUN/'coco_evaluate.py'),'--mode','whitebox','--snapshot',str(source),'--device','cuda:5'],
    [python,str(RUN/'quality.py'),'--directory',str(source),'--device','cuda:5'],
    [python,str(RUN/'report.py'),'--directory',str(source)],
]
for command in commands:
    print('RUN',command,flush=True);subprocess.run(command,cwd=ROOT,check=True)
write(source/'stage_complete.json',{'passed':True,'epochs':epochs,'steps':epochs*77,'report':str(source/'report.md')})
print('STAGE_COMPLETE',epochs,flush=True)
