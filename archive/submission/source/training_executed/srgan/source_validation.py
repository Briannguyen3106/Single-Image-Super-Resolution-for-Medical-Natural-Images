def save_preview(image_id,hr,sr,bic,folder):
    if image_id in PREVIEW_CROPS_HR: x,y,w,h=PREVIEW_CROPS_HR[image_id]
    else:
        h=w=192;x=(hr.shape[1]-w)//2;y=(hr.shape[0]-h)//2
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    for ax,(label,img) in zip(axes,[('Bicubic',bic),('MSRGAN',sr),('HR',hr)]):
        ax.imshow(img[y:y+h,x:x+w],interpolation='nearest');ax.set_title(label);ax.axis('off')
    fig.suptitle(image_id);fig.tight_layout()
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/f'{image_id}.png',dpi=120);plt.close(fig)

def finish_validation_row(item):
    image_id, lp, extra, future = item
    cpu = future.result()
    row = {'image_id':image_id,'PSNR_dB':cpu['PSNR_dB'],'SSIM':cpu['SSIM'],'LPIPS':lp,
           'PSNR_RGB_u8_crop4_dB':cpu['PSNR_RGB_u8_crop4_dB'],**extra}
    if not all(math.isfinite(row[k]) for k in ['PSNR_dB','SSIM','LPIPS','PSNR_RGB_u8_crop4_dB']):
        raise RuntimeError(f'Metric không hữu hạn tại {image_id}; chưa commit validation.')
    return row

def evaluate_validation():
    if not STATE['pending_validation']:
        return
    require_time(900)
    step=STATE['step']
    folder=RUN/'metrics'/f'update_{step:07d}_{uuid4().hex[:8]}'
    folder.mkdir(parents=True,exist_ok=False)
    rows=[];bic_rows=[]
    cached_bic=RUN/'audits/bicubic.json'
    need_bic=not cached_bic.is_file()
    if not need_bic:
        cache=json.loads(cached_bic.read_text())
        assert cache['manifest_sha256']==MANIFEST_SHA and cache['catalog_sha256']==CATALOG_SHA
        assert cache['config_protocol']==CONFIG['primary_protocol']
    started=time.perf_counter();was_training=G.training
    pending=None
    print('Validation update',step,'| Bicubic:', 'tính lần đầu' if need_bic else 'dùng kết quả đã lưu',flush=True)
    try:
        G.eval()
        VGG.to('cpu')
        OPT_G.zero_grad(set_to_none=True)
        OPT_D.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        for image_id in SPLIT['val_ids']:
            require_time(120)
            lr,hr=read_pair(image_id)
            raw=tiled_with_fallback(G,bchw(lr))
            with torch.inference_mode():
                sr_tensor=raw.clamp_(0,1)
                sr=sr_tensor[0].permute(1,2,0).cpu().numpy()
            lp=lp_distance(hr,sr,sr_tensor)
            del raw,sr_tensor
            future=CPU_METRIC_POOL.submit(cpu_image_metrics,hr,sr)
            extra={'tile_core':CURRENT_CORE}
            bic=None
            if need_bic or image_id in PREVIEW_IDS:
                bic=bicubic_for(image_id,hr)
            if need_bic:
                bic_rows.append({'image_id':image_id,**image_metrics(hr,bic)})
            if image_id in PREVIEW_IDS:
                save_preview(image_id,hr,sr,bic,RUN/'previews'/folder.name)
                                                                                             
            if pending is not None:
                rows.append(finish_validation_row(pending))
                print(f"{len(rows):02d}/50 {rows[-1]['image_id']}: PSNR={rows[-1]['PSNR_dB']:.4f} LPIPS={rows[-1]['LPIPS']:.5f}",flush=True)
            pending=(image_id,lp,extra,future)
        if pending is not None:
            rows.append(finish_validation_row(pending))
            print(f"{len(rows):02d}/50 {rows[-1]['image_id']}: PSNR={rows[-1]['PSNR_dB']:.4f} LPIPS={rows[-1]['LPIPS']:.5f}",flush=True)
        assert [r['image_id'] for r in rows]==SPLIT['val_ids']
        with (folder/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        means={k:float(np.mean([r[k] for r in rows],dtype=np.float64))
               for k in ['PSNR_dB','SSIM','LPIPS','PSNR_RGB_u8_crop4_dB']}
        baseline = dict(means) if step == 0 else STATE['baseline']
        record={'step':step,**means,'baseline_metrics':baseline,'validation_seconds':time.perf_counter()-started,
                'metrics_dir':folder.relative_to(RUN).as_posix(),'LPIPS_fallbacks_total':LPIPS_FALLBACKS,
                'training_seconds_total':STATE['train_seconds'],
                'mean_train_G_total_since_validation':None if not STATE['training_loss_count'] else
                     STATE['training_loss_sum']/STATE['training_loss_count'],
                'next_lr_g':OPT_G.param_groups[0]['lr'], 'next_lr_d':OPT_D.param_groups[0]['lr']}
        if need_bic:
            json_write(cached_bic,{'config_protocol':CONFIG['primary_protocol'],'manifest_sha256':MANIFEST_SHA,
                'catalog_sha256':CATALOG_SHA,'rows':bic_rows,
                'mean':{k:float(np.mean([r[k] for r in bic_rows])) for k in means}})
        best=STATE['best']
        if best is None or means['LPIPS']<best['metrics']['LPIPS']:
            best={'step':step,'metrics':means,'model':cpu_state(G)}
        proposed={**STATE,'baseline':baseline,'history':STATE['history']+[record],'best':best,'pending_validation':False,
                  'training_loss_sum':0.,'training_loss_count':0}
        save_last(proposed)
        STATE.update(proposed)
        sync_metadata()
        print('Validation đã lưu:',record,'| best tại',STATE['best']['step'],flush=True)
        return record
    finally:
        G.train(was_training)
        VGG.to(DEVICE).eval()

if STATE['pending_validation']:
    evaluate_validation()
else:
    print('Nối phiên tại update',STATE['step'],'; không chạy lại validation đã hoàn tất.')
