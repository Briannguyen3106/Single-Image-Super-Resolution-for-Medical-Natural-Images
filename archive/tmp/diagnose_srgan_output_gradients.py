from pathlib import Path
prefix=Path(__file__).with_name('diagnose_srgan_losses.py').read_text(encoding='utf-8').split("for filename in ['best_psnr.pt'")[0]
exec(compile(prefix,'<diagnostic_setup_only>','exec'),globals())

rows=[]
for filename in ['best_psnr.pt','best_lpips.pt','last.pt']:
    print('Output-weight gradient:',filename,flush=True)
    c=torch.load(run/filename,map_location='cpu',weights_only=True)
    epoch=c['epoch'];G=SRResNet().to(device);G.load_state_dict(c['G'])
    D=SRGANDiscriminator().to(device);D.load_state_dict(c['D']);del c
    G.requires_grad_(False);G.output.weight.requires_grad_(True)
    D.requires_grad_(False);G.train();D.eval()
    bg,bd=buffer_snapshot(G),buffer_snapshot(D)
    sr=G(lr[:4]);probe=G.output.weight
    with torch.no_grad():target_features=vgg(hr[:4])
    features=vgg(sr);content=F.mse_loss(features,target_features)
    gc=torch.autograd.grad(content,probe,retain_graph=True)[0]
    content_value=content.item();del content,features,target_features
    pixel=F.mse_loss(sr,hr[:4])
    gp=torch.autograd.grad(pixel,probe,retain_graph=True)[0]
    result={'epoch':epoch,'image_ids':ids[:4],'G_mode':'train','parameter':'G.output.weight',
        'content_loss':content_value,'content_gradient_norm':norm(gc),
        'content_vs_pixel_gradient_cosine':cosine(gc,gp),'adversarial':{}}
    for mode in ['eval','train']:
        restore(D,bd);D.train(mode=='train')
        score=D(sr);loss=F.binary_cross_entropy_with_logits(score,torch.ones_like(score))
        ga=torch.autograd.grad(loss,probe,retain_graph=mode=='eval')[0]
        result['adversarial'][mode]={'loss':loss.item(),'unweighted_gradient_norm':norm(ga),
            'weighted_adv_over_content_gradient_norm':.001*norm(ga)/norm(gc),
            'adv_vs_pixel_gradient_cosine':cosine(ga,gp)}
        del score,loss,ga
    restore(G,bg);restore(D,bd)
    assert all(torch.equal(v,bg[k]) for k,v in G.named_buffers())
    assert all(torch.equal(v,bd[k]) for k,v in D.named_buffers())
    assert all(p.grad is None for net in [G,D,vgg] for p in net.parameters())
    rows.append(result);print(json.dumps(result,indent=2),flush=True)
    del G,D,bg,bd,sr,probe,gc,gp,pixel
    torch.cuda.empty_cache()
out=ROOT/'outputs/code_audit/srgan_run63_output_gradient_diagnostic.json'
out.write_text(json.dumps({'rows':rows,'optimizer_steps':0,'BN_buffers_restored':True},indent=2),encoding='utf-8')
print('SAVED',out,flush=True)
