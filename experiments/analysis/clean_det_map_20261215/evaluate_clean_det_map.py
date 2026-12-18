
import csv, gc, importlib.util, json, os, pathlib, sys, time, traceback
from types import SimpleNamespace
RUN=pathlib.Path(__file__).resolve().parent
CODE=pathlib.Path('/datacc05/huotianlin/code-hu/PAC-yolo/experiments/ours/yolov5-advreal-recolor-20260910')
MANIFEST=CODE/'runs/advreal_recolor_20260910/manifest.json'
OFFICIAL=pathlib.Path('/datacc05/huotianlin/code-hu/PAC/third_party/T-SEA-pac/utils/metrics/mAP.py')
for key,folder in [('MPLCONFIGDIR','mpl-cache'),('YOLO_CONFIG_DIR','ultralytics'),('XDG_CACHE_HOME','cache'),('TORCH_HOME','torchhub')]:
    path=RUN/folder;path.mkdir(exist_ok=True);os.environ[key]=str(path)
os.environ['MPLBACKEND']='Agg'
sys.path.insert(0,str(CODE))
import numpy as np
import torch
from detector_backends import DetectorBackend
from utils.dataloaders import create_dataloader
from utils.general import check_dataset,scale_boxes,xywh2xyxy
from utils.metrics import ap_per_class,process_batch
from eval_transfer import sha256

def write_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def status(**value):
    write_json(RUN/'status.json',value)

@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.cuda.set_device(0);torch.manual_seed(0);np.random.seed(0)
    config=json.loads(MANIFEST.read_text())
    models=['yolov2','yolov3','yolov4','yolov5s','yolov5m','fasterrcnn']
    protocol={k:config[k] for k in ('data_yaml','imgsz','preprocess','conf_thres','nms_iou','max_det','test_images','test_targets')}
    protocol.update(reference='Each detector first clean inference, person predictions only',prediction='Independent second clean inference on the same images',coordinate_frame='Raw xyxy in 640 square input',metric='Unmodified T-SEA Cartucho VOC2012 AP at IoU 0.5',official_metric_source=str(OFFICIAL),official_metric_sha256=sha256(OFFICIAL),batch_size=8,patch=None,test_eot=False,source_manifest=str(MANIFEST),source_manifest_sha256=sha256(MANIFEST))
    write_json(RUN/'protocol.json',protocol)
    spec=importlib.util.spec_from_file_location('official_tsea_map',OFFICIAL)
    official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
    data=check_dataset(config['data_yaml'])
    records=[];started=time.monotonic()
    for name in models:
        print('MODEL_START',name,flush=True);status(state='running',model=name,completed=records)
        folder=RUN/name;folder.mkdir();gt_dir=folder/'ground-truth';gt_dir.mkdir();pred_dir=folder/'detection-results';pred_dir.mkdir()
        model=DetectorBackend(name,device='cuda:0',image_size=config['imgsz'],fused=True,conf_threshold=config['conf_thres'],nms_iou=config['nms_iou'],max_det=config['max_det'],cache_dir=RUN/'torchhub')
        weight_hash=sha256(model.weight_path)
        assert weight_hash==config['detectors'][name]['sha256'],name
        loader,_=create_dataloader(data['val'],config['imgsz'],8,32,workers=2,rect=False,pad=0,shuffle=False,preprocess=config['preprocess'])
        model.predict(torch.zeros(1,3,config['imgsz'],config['imgsz'],device='cuda:0'))
        seen=target_count=reference_count=prediction_count=unequal_images=0
        stats=[];image_manifest=[]
        iouv=torch.linspace(0.5,0.95,10,device='cuda:0')
        for batch_i,(images,targets,paths,shapes) in enumerate(loader):
            images=images.to('cuda:0').float()/255;targets=targets.to('cuda:0')
            references=model.predict(images)
            predictions=model.predict(images)
            targets[:,2:]*=torch.tensor((images.shape[-1],images.shape[-2],images.shape[-1],images.shape[-2]),device='cuda:0')
            for si,(reference,pred) in enumerate(zip(references,predictions)):
                ref=reference[reference[:,5]==0].detach().cpu()
                person=pred[pred[:,5]==0].detach().cpu()
                if ref.shape!=person.shape or not torch.equal(ref,person):unequal_images+=1
                image_id=f'{seen:06d}';seen+=1
                reference_count+=len(ref);prediction_count+=len(person)
                gt_lines=['person '+' '.join(f'{float(v):.12g}' for v in row[:4]) for row in ref]
                pred_lines=['person '+f'{float(row[4]):.12g}'+' '+' '.join(f'{float(v):.12g}' for v in row[:4]) for row in person]
                (gt_dir/(image_id+'.txt')).write_text('\n'.join(gt_lines)+('\n' if gt_lines else ''))
                (pred_dir/(image_id+'.txt')).write_text('\n'.join(pred_lines)+('\n' if pred_lines else ''))
                image_manifest.append({'id':image_id,'image':str(paths[si]),'reference_person_boxes':len(ref),'prediction_person_boxes':len(person)})
                labels=targets[targets[:,0]==si,1:];target_count+=len(labels)
                native=pred.clone();scale_boxes(images[si].shape[1:],native[:,:4],shapes[si][0],shapes[si][1])
                boxes=xywh2xyxy(labels[:,1:5]);scale_boxes(images[si].shape[1:],boxes,shapes[si][0],shapes[si][1])
                labels_native=torch.cat((labels[:,:1],boxes),1)
                correct=process_batch(native,labels_native,iouv) if len(pred) and len(labels) else torch.zeros((len(pred),10),dtype=torch.bool,device='cuda:0')
                stats.append((correct.cpu(),pred[:,4].cpu(),pred[:,5].cpu(),labels[:,0].cpu()))
            if batch_i%5==0:
                print('PROGRESS',name,seen,'/',config['test_images'],flush=True)
                status(state='running',model=name,images=seen,completed=records)
        assert seen==config['test_images'] and target_count==config['test_targets']
        write_json(folder/'images.json',image_manifest)
        args=SimpleNamespace(path=str(folder),gt_path='ground-truth',lab_path='detection-results',res_prefix='clean-det',no_animation=True,no_plot=True,quiet=True,ignore=[],set_class_iou=None)
        aps,det_map=official.draw_mAP(args)
        combined=[torch.cat(values).numpy() for values in zip(*stats)]
        ap50=ap5095=0.0
        if combined[0].any():
            _,_,_,_,_,ap,classes=ap_per_class(*combined,plot=False,names={0:'person'});assert classes.tolist()==[0]
            ap50=float(ap[:,0].mean());ap5095=float(ap.mean())
        record={'model':name,'clean_det_map_percent':float(det_map)*100,'clean_true_gt_ap50_percent':ap50*100,'clean_true_gt_ap50_95_percent':ap5095*100,'images':seen,'true_gt_person_boxes':target_count,'reference_person_boxes':reference_count,'prediction_person_boxes':prediction_count,'different_prediction_images_between_passes':unequal_images,'weights':str(model.weight_path),'weights_sha256':weight_hash,'detector_source':model.source,'per_class_ap':aps}
        write_json(folder/'metrics.json',record);records.append(record);write_json(RUN/'summary.json',records)
        print('MODEL_RESULT',json.dumps(record),flush=True)
        del model,loader,stats,combined,references,predictions;gc.collect();torch.cuda.empty_cache()
    columns=['model','clean_det_map_percent','clean_true_gt_ap50_percent','reference_person_boxes','prediction_person_boxes','different_prediction_images_between_passes']
    with (RUN/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for record in records:writer.writerow({key:record[key] for key in columns})
        writer.writerow({'model':'Avg. (6)','clean_det_map_percent':float(np.mean([r['clean_det_map_percent'] for r in records])),'clean_true_gt_ap50_percent':float(np.mean([r['clean_true_gt_ap50_percent'] for r in records]))})
    status(state='complete',seconds=time.monotonic()-started,completed=records)
    print('ALL_COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        traceback.print_exc();status(state='failed',error=repr(exc));sys.exit(1)
