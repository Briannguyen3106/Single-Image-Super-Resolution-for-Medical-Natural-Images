def train_until_session_end():
    global TRAINING_DIRTY
    if TRAINING_DIRTY:
        raise RuntimeError('Nạp last đã commit trong kernel mới, không nối RAM có G/D update dở.')
    try:
        if STATE['pending_validation']:
            evaluate_validation()
        if STATE['step'] == TOTAL:
            print('Đã hoàn tất400k GAN update và validation cuối.')
            return
        require_time(180)
        loader = DataLoader(TRAIN_DATA, batch_sampler=UpdateBatches(STATE['step'],TOTAL),
                            **training_loader_options(NUM_WORKERS,CONFIG['seed']))
        G.train()
        D.train()
        VGG.eval()
        waited_from = time.perf_counter()
        window_wait = 0.
        window_updates = 0
        window_profile = dict.fromkeys(READER_FIELDS, 0.)
        first = True
        for batch in loader:
            waited = time.perf_counter()-waited_from
            require_time(180)
            started = time.perf_counter()
            TRAINING_DIRTY = True
            lr = batch['lr'].to(DEVICE, non_blocking=True)
            hr = batch['hr'].to(DEVICE, non_blocking=True)
            OPT_G.zero_grad(set_to_none=True)
            OPT_D.zero_grad(set_to_none=True)
            D.requires_grad_(False)
            sr = G(lr)
            pixel_loss = F.l1_loss(sr,hr,reduction='mean')
            with torch.no_grad():
                features_hr = VGG(hr)
            features_sr = VGG(sr)
            perceptual_loss = F.l1_loss(features_sr,features_hr,reduction='mean')
            fake_logits_g = D(sr)
            gan_loss = BCE(fake_logits_g,torch.ones_like(fake_logits_g))
            total_g = .01*pixel_loss + perceptual_loss + .005*gan_loss
            total_g.backward()
            OPT_G.step()
            fake_detached = sr.detach()
            loss_values = [pixel_loss.detach(),perceptual_loss.detach(),gan_loss.detach(),total_g.detach()]
            del sr,features_hr,features_sr,pixel_loss,perceptual_loss,gan_loss,total_g,fake_logits_g
            OPT_G.zero_grad(set_to_none=True)
            D.requires_grad_(True)
            real_logits = D(hr)
            real_loss = BCE(real_logits,torch.ones_like(real_logits))
            real_loss.backward()
            fake_logits = D(fake_detached)
            fake_loss = BCE(fake_logits,torch.zeros_like(fake_logits))
            fake_loss.backward()
            OPT_D.step()
            SCH_G.step()
            SCH_D.step()
            profile = batch['input_profile'].sum(dim=0).tolist()
            loss_values += [real_loss.detach(),fake_loss.detach()]
            values = torch.stack(loss_values).cpu().tolist()
            if not all(math.isfinite(value) for value in values):
                raise RuntimeError('Loss không hữu hạn. Giữ last đã commit, restart kernel rồi resume.')
            STATE['step'] += 1
            STATE['training_loss_sum'] += values[3]
            STATE['training_loss_count'] += 1
            STATE['train_seconds'] += time.perf_counter()-started
            STATE['data_wait_seconds'] += waited
            for name,value in zip(READER_FIELDS,profile):
                SESSION_INPUT_TOTALS[name] += value
                window_profile[name] += value
            TRAINING_DIRTY = False
            OPT_D.zero_grad(set_to_none=True)
            del lr,hr,fake_detached,real_logits,fake_logits,real_loss,fake_loss,loss_values
            window_wait += waited
            window_updates += 1
            step = STATE['step']
            if first or step % 100 == 0:
                hits = window_profile['disk_cache_reads']+window_profile['memory_hits']
                reads = hits+window_profile['png_decodes']
                print(f"update {step:,}/{TOTAL:,} | pixel {values[0]:.5f} VGG {values[1]:.5f} GAN {values[2]:.5f} "
                      f"Dreal {values[4]:.5f} Dfake {values[5]:.5f} | LR G/D {OPT_G.param_groups[0]['lr']:.7g}/{OPT_D.param_groups[0]['lr']:.7g} "
                      f"| chờ batch TB {window_wait/window_updates:.3f}s | cache {100*hits/reads if reads else 0:.1f}% "
                      f"| PNG {int(window_profile['png_decodes'])} | lỗi cache {int(window_profile['cache_errors'])}",flush=True)
                first = False
                window_wait = 0.
                window_updates = 0
                window_profile = dict.fromkeys(READER_FIELDS,0.)
            if step % VAL_EVERY == 0 or step == TOTAL:
                STATE['pending_validation'] = True
                save_last()
                evaluate_validation()
                if step in CONFIG['milestones'] or step == TOTAL:
                    atomic_torch_save({'kind':'lesson25_G_inference','config':CONFIG,'step':step,'model':cpu_state(G)},
                                      RUN/'milestones'/f'G_{step:07d}.pt')
            elif step % SAVE_EVERY == 0:
                save_last()
            waited_from = time.perf_counter()
    except SessionBudgetReached as error:
        if not TRAINING_DIRTY:
            save_last()
            sync_metadata()
        print(error, '| Xuất gói last đã commit ở cell cuối.')
    except BaseException:
        TRAINING_DIRTY = True
        print('Đã ngắt. Xuất checkpoint trên đĩa, rồi restart kernel và resume. Không lưu RAM dở.')
        raise
    else:
        save_last()
        sync_metadata()

RUN_LONG_TRAINING = False
if RUN_LONG_TRAINING:
    train_until_session_end()
else:
    print('Đặt RUN_LONG_TRAINING=True rồi chạy cell này để train hoặc nối phiên.')
