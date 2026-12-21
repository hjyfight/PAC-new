"""Audit and report frozen PNAP-DETR white-box and black-box results."""
import argparse,csv,json,subprocess,sys
from pathlib import Path
import numpy as np
from common import BASE, ROOT, RUN, read, sha, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args();directory=args.directory.resolve()
    subprocess.run([sys.executable,str(RUN/"audit.py"),"--directory",str(directory)],check=True)
    snapshot=read(directory/'snapshot.json')
    assert snapshot['passed']
    epochs=snapshot['training_epochs']
    ap=read(directory/'coco_eval/complete.json')['results']
    old=read(directory/'evaluation_complete.json')['results']
    quality=read(directory/'quality/complete.json')
    assert quality['passed'] and quality['images']==288 and quality['persons']==589
    rows=[]
    for name in ['best','final']:
        item=next(r for r in ap if r['patch_id']=='whitebox_'+name)
        attack=next(r for r in old if r['patch_id']=='whitebox_'+name)
        assert item['patch_sha256']==attack['patch_sha256']==snapshot[name+'_sha256']==quality['patches'][name]
        for region in ['person_roi_per_image','content_rect']:
            q=next(r for r in quality['summary'] if r['method']==name and r['region']==region)
            rows.append({'checkpoint':name,'training_epochs':epochs,'training_steps':epochs*77,'region':region,
                         'map50_pct':item['map50_pct'],'map50_95_pct':item['map50_95_pct'],
                         'asr_pct':attack['conditional_asr']*100,'asr_numerator':attack['conditional_asr_numerator'],
                         'asr_denominator':attack['conditional_asr_denominator'],
                         'psnr_db':q['psnr_db_mean'],'ssim':q['ssim_mean'],'lpips':q['lpips_mean'],
                         'patch_sha256':item['patch_sha256']})
    with (directory/'results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    clean=next(r for r in ap if r['patch_id']=='clean')
    lines=['# PNAP-DETR 白盒与黑盒实验','',f'白盒预算：{epochs} 轮，{epochs*77} 次更新。'+('完整 500 轮训练已完成。' if epochs==500 else '这是明确标注预算的中间白盒实验，完整 500 轮训练继续。'),'',
           f"DETR 干净图：mAP50={clean['map50_pct']:.4f}%，mAP50:95={clean['map50_95_pct']:.4f}%。",'',
           '白盒：针对 DETR 优化 PNAP 的 SD 1.5 潜变量。best 按训练轮均总损失选择，final 固定为预算的最后一轮。三项隐蔽性指标以下使用人体 ROI，先平均每图内人体，再对 288 图平均。','',
           '| 检查点 | mAP50 ↓ (%) | mAP50:95 ↓ (%) | ASR ↑ (%) | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['region']=='person_roi_per_image':lines.append(f"| {r['checkpoint']} | {r['map50_pct']:.4f} | {r['map50_95_pct']:.4f} | {r['asr_pct']:.4f} | {r['psnr_db']:.4f} | {r['ssim']:.6f} | {r['lpips']:.6f} |")
    lines.extend(['','去 padding 的有效整图：','','| 检查点 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |','|---|---:|---:|---:|'])
    for r in rows:
        if r['region']=='content_rect':lines.append(f"| {r['checkpoint']} | {r['psnr_db']:.4f} | {r['ssim']:.6f} | {r['lpips']:.6f} |")
    black=read(RUN/'blackbox/coco_eval/complete.json')['results']
    black_asr=read(RUN/'blackbox/evaluation_complete.json')['results']
    black_rows=[]
    lines.extend(['','黑盒：六个已完成 500 轮的 PNAP 训练源，各自 best 补丁迁移到 DETR。','','| 训练源 → DETR | mAP50 ↓ (%) | mAP50:95 ↓ (%) | ASR ↑ (%) |','|---|---:|---:|---:|'])
    for source in ['yolov2','yolov3','yolov4','yolov5s','yolov5m','fasterrcnn']:
        item=next(r for r in black if r['patch_id']==source+'_best')
        attack=next(r for r in black_asr if r['patch_id']==source+'_best')
        assert item['patch_sha256']==attack['patch_sha256']
        r={'source':source,'map50_pct':item['map50_pct'],'map50_95_pct':item['map50_95_pct'],'asr_pct':attack['conditional_asr']*100}
        black_rows.append(r);lines.append(f"| {source} | {r['map50_pct']:.4f} | {r['map50_95_pct']:.4f} | {r['asr_pct']:.4f} |")
    means={key:float(np.mean([r[key] for r in black_rows])) for key in ['map50_pct','map50_95_pct','asr_pct']}
    lines.append(f"| 六源均值 | {means['map50_pct']:.4f} | {means['map50_95_pct']:.4f} | {means['asr_pct']:.4f} |")
    lines.extend(['','模型：官方 Facebook DETR-R50，6 层编码器/6 层解码器、100 个查询，官方 COCO 权重，固定源码提交和 SHA-256 见 evidence/detr_provenance.json。原生解码、无 NMS。','',
                  '数据：INRIA Train614/Test288，测试 589 个人体。原尺寸 RGB127 居中填充，再 PIL 双线性缩放 640；GT 框中心贴方形补丁，面积为框的 25%；测试 EOT 关闭。','',
                  'PNAP：冻结 SD 1.5 UNet/VAE/文本编码器，只训练 1×4×64×64 潜变量；50 步初始化、[601,401,201,1] 四步 DDIM、guidance=7、原 Pomeranian prompt。Adam AMSGrad，lr=0.001；检测损失 + 0.01×NPS + max(2.5×TV,0.1)，float32。','',
                  'DETR 检测损失是逐图最大 person 查询概率的均值。这是新增的 DETR 适配目标，不能称为已核实 PNAP 论文中的 DETR 设置。','',
                  '主 mAP 使用官方 pycocotools COCOeval：person 类、IoU 0.50:0.95、101 个 recall 采样点、maxDets=100。DETR 的无 NMS 查询采用置信度排序匹配；旧 YOLO AP 匹配口径仅保留在 eval/ 中作诊断，不作为主结果。','',
                  'ASR：clean 下 conf≥0.5、IoU≥0.5 检出的 GT，在贴补丁后漏检的比例；一对一匹配，分母固定为 clean 检出的 GT。mAP 与 ASR 是不同统计量。','',
                  'PSNR/SSIM 计算于实际贴图 float32 RGB 转 float64；SSIM 为 11×11 高斯窗口、sigma=1.5、总体协方差、RGB 平均。LPIPS 为官方 AlexNet v0.1；人体 ROI bicubic 224×224，align_corners=False。','',
                  '当前白盒结果路径：'+str(directory.relative_to(ROOT))+'。results.csv 保存完整指标；coco_eval/ 保存原生预测和官方 AP，eval/ 保存 ASR 计数，quality/ 保存逐图、逐人指标和精确 float32 样例。','',
                  '500 轮训练与自动评测状态见 whitebox/status.json、train.log、whitebox/history.jsonl 和 full_controller.log。完整训练结束后会自动评测并更新最终报告；中间报告单独保留。'])
    text='\n'.join(lines)+'\n';(directory/'report.md').write_text(text);(RUN/'report.md').write_text(text)
    validation={'passed':True,'whitebox_epochs':epochs,'whitebox_steps':epochs*77,'whitebox_results':rows,'blackbox_best_mean':means,
                'official_coco_ap':True,'all_patch_hashes_match':True,'images':288,'persons':589,'formal_training_complete':epochs==500}
    write(directory/'validation.json',validation);print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
