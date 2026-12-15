def train_until_session_end():
    global TRAINING_DIRTY
    if TRAINING_DIRTY:
        raise RuntimeError('RAM có update dở; nạp last.pt đã lưu trước khi tiếp tục.')
    if STATE['pending_validation']:
        evaluate_validation()
    if STATE['step']==TOTAL:
        print('Đã đủ1Mupdate.');return
    loader=DataLoader(TRAIN_DATA,batch_sampler=UpdateBatches(STATE['step'],TOTAL),
        **training_loader_options(NUM_WORKERS,CONFIG['seed']))
    G.train()
    print(f"Training GPU0 từ update {STATE['step']+1:,}; ảnh mới gặp sẽ lưu cache theo nhu cầu.",flush=True)
    waiting_started=time.perf_counter()
    window_wait=0.;window_updates=0;window_reads={key:0. for key in READER_FIELDS}
    first_update=True
    try:
        for batch in loader:
            wait=time.perf_counter()-waiting_started
            require_time(180)
            started=time.perf_counter()
            TRAINING_DIRTY=True
            lr=batch['lr'].to(DEVICE,non_blocking=True)
            hr=batch['hr'].to(DEVICE,non_blocking=True)
            OPT.zero_grad(set_to_none=True)
            sr=G(lr)
            loss=F.l1_loss(sr,hr,reduction='mean')
            loss.backward()
            OPT.step();SCHEDULER.step()
            profile=batch['input_profile'].sum(dim=0).tolist()
            value=float(loss.detach())
            if not math.isfinite(value):
                raise RuntimeError('Loss không hữu hạn; nạp lại last.pt đã lưu.')
            STATE['step']+=1
            STATE['training_loss_sum']+=value
            STATE['training_loss_count']+=1
            STATE['train_seconds']+=time.perf_counter()-started
            STATE['data_wait_seconds']=STATE.get('data_wait_seconds',0.)+wait
            for key,amount in zip(READER_FIELDS,profile):
                SESSION_INPUT_TOTALS[key]+=amount;window_reads[key]+=amount
            window_wait+=wait;window_updates+=1
            TRAINING_DIRTY=False
            step=STATE['step']
            del lr,hr,sr,loss
            if first_update or step%100==0:
                hits=window_reads['disk_cache_reads']+window_reads['memory_hits']
                reads=hits+window_reads['png_decodes']
                hit_pct=100*hits/reads if reads else 0.
                print(f"update {step:,}/{TOTAL:,} | L1={value:.6f} | LR={OPT.param_groups[0]['lr']:.8g} "
                      f"| chờ batch TB {window_wait/window_updates:.3f}s | dùng cache {hit_pct:.1f}% "
                      f"| giải mã PNG {int(window_reads['png_decodes'])} "
                      f"| bỏ ghi cache {int(window_reads['cache_write_skips'])} "
                      f"| lỗi cache {int(window_reads['cache_errors'])}",flush=True)
                first_update=False
                window_wait=0.;window_updates=0;window_reads={key:0. for key in READER_FIELDS}
            if step%VAL_EVERY==0 or step==TOTAL:
                STATE['pending_validation']=True
                save_last()
                evaluate_validation()
                if step%250000==0:
                    atomic_torch_save({'kind':'lesson24_G_inference','config':CONFIG,'step':step,'model':cpu_state(G)},
                                      RUN/f'G_cycle_{step:07d}.pt')
            elif step%SAVE_EVERY==0:
                save_last()
            waiting_started=time.perf_counter()
    except SessionBudgetReached as error:
        assert not TRAINING_DIRTY
        save_last();sync_metadata()
        print(error,'| đã lưu update',STATE['step'],'| pending',STATE['pending_validation'])
    except BaseException:
        TRAINING_DIRTY=True
        print('Đã ngắt; tiếp tục từ last.pt đã lưu, không ghi trạng thái RAM dở đè checkpoint.')
        raise
    else:
        save_last();sync_metadata()

RUN_LONG_TRAINING = False
if RUN_LONG_TRAINING:
    train_until_session_end()
else:
    print('Đặt RUN_LONG_TRAINING=True ở cell này để bắt đầu/tiếp tục training.')
