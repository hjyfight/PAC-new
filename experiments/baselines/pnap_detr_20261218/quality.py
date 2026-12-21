"""PSNR, SSIM and LPIPS of frozen PNAP checkpoints under the shared pixel protocol."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import math
import multiprocessing
from pathlib import Path
import sys

from common import BASE, ROOT, RUN, read, runtime, sha, write
runtime()
PREVIOUS = ROOT/'experiments/analysis/p_series_advpatch_pnap_metrics_20261111'
PILOT = ROOT/'experiments/analysis/psnr_ssim_five_20261018'
sys.path.insert(1, str(ROOT/'experiments/analysis/kmeans_advpatch_metrics_20261218/.deps'))
sys.path.insert(1, str(PILOT/'.deps'))
sys.path.insert(0, str(ROOT/'experiments/analysis/article_png_metrics_20261216'))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import lpips
from pixel_metrics import crop, measure_image, SSIM_ARGS
from utils.dataloaders import create_dataloader
from utils.general import check_dataset
from utils.patch import apply_patch, load_patch


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--device', default='cuda:5')
    parser.add_argument('--workers', type=int, default=4)
    args=parser.parse_args()
    source=args.directory.resolve()
    output=source/'quality';output.mkdir(exist_ok=True)
    if (output/'complete.json').exists():raise SystemExit('Completed image metrics already exist')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    device=torch.device(args.device)
    checkpoint=RUN/'runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():checkpoint.symlink_to(PREVIOUS/'runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth')
    learned=PILOT/'.deps/lpips/weights/v0.1/alex.pth'
    model=lpips.LPIPS(net='alex',version='0.1',spatial=False,model_path=str(learned),verbose=False).to(device).eval()
    patches={name:load_patch(source/'patches'/f'{name}.pt') for name in ['best','final']}
    config=read(BASE/'protocol.json')
    _,dataset=create_dataloader(check_dataset(config['data_yaml'])['val'],640,1,32,workers=0,shuffle=False,preprocess='advpatch')
    geometry={Path(item['image']).name:item for item in read(PREVIOUS/'sample_manifest.json')}
    pending,image_rows,person_rows=deque(),[],[]
    methods=list(patches)
    def tensor(array):return torch.from_numpy(np.ascontiguousarray(array)).permute(2,0,1).unsqueeze(0).float()
    def score(ref,candidates):
        return model(ref.mul(2).sub(1).clamp(-1,1).to(device),candidates.mul(2).sub(1).clamp(-1,1).to(device)).reshape(-1).cpu().numpy().astype(np.float64)
    def collect():
        future,common,lp_image,lp_person=pending.popleft()
        images,persons=future.result()
        for row in images:image_rows.append({**common,**row,'lpips':lp_image[(row['method'],row['region'])]})
        for row in persons:
            import json
            row['roi_xyxy']=json.dumps(row['roi_xyxy'])
            person_rows.append({**common,**row,'lpips':lp_person[(row['method'],row['person_index'])]})
    with torch.inference_mode(),ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for index in range(288):
            image,targets,path,shapes=dataset[index]
            name=Path(path).name;g=geometry[name]
            clean=image.float().div(255).unsqueeze(0)
            reference=clean[0].permute(1,2,0).contiguous().numpy()
            assert hashlib.sha256(reference.tobytes()).hexdigest()==g['clean_tensor_sha256']
            candidates=[]
            coverage=apply_patch(torch.zeros_like(clean),targets,torch.ones(3,300,300),0.25).bool()
            for patch in patches.values():
                attacked=apply_patch(clean,targets,patch,0.25)
                assert torch.equal(attacked[~coverage],clean[~coverage])
                candidates.append(attacked[0].permute(1,2,0).contiguous().numpy())
            boxes,content=g['person_rois'],g['content_xyxy']
            assert len(boxes)==len(targets) and all(min(b[2]-b[0],b[3]-b[1])>=11 for b in boxes)
            lp_image,lp_person={},{}
            ref=tensor(crop(reference,content)).expand(2,-1,-1,-1)
            content_candidates=torch.cat([tensor(crop(candidate,content)) for candidate in candidates])
            for method,value in zip(methods,score(ref,content_candidates)):lp_image[(method,'content_rect')]=float(value)
            rois=torch.cat([F.interpolate(tensor(crop(reference,b)),(224,224),mode='bicubic',align_corners=False) for b in boxes])
            for method,candidate in zip(methods,candidates):
                candidate_rois=torch.cat([F.interpolate(tensor(crop(candidate,b)),(224,224),mode='bicubic',align_corners=False) for b in boxes])
                values=np.concatenate([score(rois[j:j+16],candidate_rois[j:j+16]) for j in range(0,len(boxes),16)])
                lp_image[(method,'person_roi_per_image')]=float(values.mean())
                for j,value in enumerate(values):lp_person[(method,j)]=float(value)
            common={'image':name,'image_id':index,'clean_tensor_sha256':hashlib.sha256(reference.tobytes()).hexdigest()}
            pending.append((pool.submit(measure_image,(reference,candidates,methods,content,boxes,list(range(len(boxes))))),common,lp_image,lp_person))
            if len(pending)>=args.workers*2:collect()
            if name=='person_and_bike_095.png' or index==0:
                folder=output/'example_images'/Path(name).stem;folder.mkdir(parents=True,exist_ok=True)
                for method,array in [('clean',reference)]+list(zip(methods,candidates)):
                    pixels=np.rint(array*255).clip(0,255).astype(np.uint8)
                    Image.fromarray(pixels).save(folder/f'{method}.png')
                    Image.fromarray(crop(pixels,content)).save(folder/f'{method}_content.png')
                    for j,b in enumerate(boxes):Image.fromarray(crop(pixels,b)).save(folder/f'{method}_roi{j:02d}.png')
                np.savez_compressed(folder/'exact_metric_inputs.npz',clean=reference,**dict(zip(methods,candidates)))
            if (index+1)%24==0:print(f'{index+1}/288',flush=True)
        while pending:collect()
    assert len(image_rows)==1152 and len(person_rows)==1178
    summary=[]
    for method in methods:
        for region in ['content_rect','person_roi_per_image']:
            selected=[r for r in image_rows if r['method']==method and r['region']==region]
            assert len(selected)==288
            row={'method':method,'region':region,'images':288}
            for field in ['psnr_db','ssim','lpips']:
                values=np.array([r[field] for r in selected]);assert np.isfinite(values).all()
                row[field+'_mean']=float(values.mean());row[field+'_sd']=float(values.std(ddof=1))
            summary.append(row)
    for name,rows in [('summary.csv',summary),('per_image.csv',image_rows),('per_person.csv',person_rows)]:write_csv(output/name,rows)
    write(output/'complete.json',{'passed':True,'images':288,'persons':589,'summary':summary,'outside_patch_unchanged':True,
                                 'patches':{name:sha(source/'patches'/f'{name}.pt') for name in methods},'ssim':SSIM_ARGS,
                                 'lpips_backbone_sha256':sha(checkpoint),'lpips_learned_sha256':sha(learned),
                                 'reference':'same clean image','aggregation':'within-image person average, then 288 image mean',
                                 'script_sha256':sha(__file__)})
    print(summary,flush=True)


if __name__=='__main__':main()
