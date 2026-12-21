"""Independent count, hash, ASR and image-metric aggregation audit."""
import argparse,csv
from pathlib import Path
import numpy as np
import torch
from common import RUN,read,sha,write

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--directory',type=Path,required=True)
args=parser.parse_args();source=args.directory.resolve()
snapshot=read(source/'snapshot.json');epochs=snapshot['training_epochs']
quality=read(source/'quality/complete.json');assert quality['passed']
with (source/'quality/per_image.csv').open() as stream:images=list(csv.DictReader(stream))
with (source/'quality/per_person.csv').open() as stream:persons=list(csv.DictReader(stream))
assert len(images)==1152 and len(persons)==1178
for name in ['best','final']:
    path=source/'patches'/f'{name}.pt'
    assert sha(path)==snapshot[name+'_sha256']==quality['patches'][name]
    metadata=torch.load(path,map_location='cpu',weights_only=False)
    assert metadata['optimization_source']=='detr' and not metadata['smoke'] and 1<=metadata['epoch']<=epochs
    if name=='final':assert metadata['epoch']==epochs and metadata['steps']==epochs*77
    for region in ['person_roi_per_image','content_rect']:
        selected=[r for r in images if r['method']==name and r['region']==region]
        assert len(selected)==288 and len({r['image'] for r in selected})==288
        summary=next(r for r in quality['summary'] if r['method']==name and r['region']==region)
        for field in ['psnr_db','ssim','lpips']:
            values=np.array([float(r[field]) for r in selected]);assert np.isfinite(values).all()
            assert abs(values.mean()-summary[field+'_mean'])<1e-12
        if region=='person_roi_per_image':
            assert sum(int(r['roi_count']) for r in selected)==589
            for row in selected:
                local=[r for r in persons if r['method']==name and r['image']==row['image']]
                assert len(local)==int(row['roi_count'])
                for field in ['psnr_db','ssim','lpips']:
                    assert abs(np.mean([float(r[field]) for r in local])-float(row[field]))<1e-12
    before=read(source/'eval/clean/detected_gt.json')
    after=read(source/'eval'/('whitebox_'+name)/'detected_gt.json')
    numerator=denominator=targets=0
    for a,b in zip(before,after,strict=True):
        assert a['image']==b['image']
        clean,attacked=np.array(a['detected_gt'],bool),np.array(b['detected_gt'],bool)
        assert clean.shape==attacked.shape
        targets+=len(clean);denominator+=int(clean.sum());numerator+=int((clean&~attacked).sum())
    metric=read(source/'eval'/('whitebox_'+name)/'metrics.json')
    assert targets==589 and denominator==metric['conditional_asr_denominator'] and numerator==metric['conditional_asr_numerator']
    assert abs(numerator/denominator-metric['conditional_asr'])<1e-12
    native=read(source/'coco_eval'/('whitebox_'+name)/'metrics.json')
    assert native['patch_sha256']==metric['patch_sha256']==snapshot[name+'_sha256']
    assert native['weights_sha256']==read(RUN/'evidence/detr_provenance.json')['weight_sha256']
    predictions=read(source/'coco_eval'/('whitebox_'+name)/'predictions.json')
    counts={i:0 for i in range(1,289)}
    for prediction in predictions:
        counts[prediction['image_id']]+=1
        assert prediction['category_id']==1 and 0.001<=prediction['score']<=1
        assert np.isfinite(prediction['bbox']).all() and prediction['bbox'][2]>=0 and prediction['bbox'][3]>=0
    assert max(counts.values())<=100
for folder in (source/'quality/example_images').iterdir():
    from PIL import Image
    with np.load(folder/'exact_metric_inputs.npz') as data:
        for name in ['clean','best','final']:
            pixels=np.rint(data[name]*255).clip(0,255).astype(np.uint8)
            assert np.array_equal(pixels,np.asarray(Image.open(folder/f'{name}.png')))
gt=read(source/'coco_eval/ground_truth.json');assert len(gt['images'])==288 and len(gt['annotations'])==589
result={'passed':True,'epochs':epochs,'training_steps':epochs*77,'images':288,'persons':589,
        'native_coco_ap':True,'patch_weight_hashes_match':True,'asr_counts_recomputed':True,
        'person_to_image_to_dataset_aggregation_verified':True,'exact_example_inputs_verified':True}
write(source/'audit.json',result);print(result)
