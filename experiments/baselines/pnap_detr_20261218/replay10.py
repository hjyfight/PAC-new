"""Replay the first ten epochs of the frozen 500-epoch PNAP-DETR training protocol."""
import hashlib
from common import RUN, sha, write

source=(RUN/'train.py').read_text()
replacements=[
    ('else "whitebox")','else "replay_e010")',1),
    ('1 if args.smoke_steps else 500','1 if args.smoke_steps else 10',1),
    ('"epochs": 500, "batch"','"epochs": 10, "batch"',1),
    ('"expected_steps": 500*77','"expected_steps": 10*77',1),
    ('train_complete.json','replay_complete.json',2),
]
for old,new,count in replacements:
    assert source.count(old)==count,(old,source.count(old))
    source=source.replace(old,new)
generated=RUN/'runtime/replay10_training.py'
generated.write_text(source)
write(RUN/'replay_e010_protocol.json',{'epochs':10,'steps':770,'seed':1176426343,
      'purpose':'independent replay of epochs 1..10; full 500-epoch training continues',
      'selection':'minimum epoch mean training loss in epochs 1..10, fixed epoch-10 final',
      'parent_training_sha256':sha(RUN/'train.py'),'parent_protocol_sha256':sha(RUN/'protocol.json'),
      'replay_driver_sha256':sha(__file__),'generated_training_sha256':hashlib.sha256(source.encode()).hexdigest()})
exec(compile(source,str(generated),'exec'),{'__name__':'__main__','__file__':str(generated)})
