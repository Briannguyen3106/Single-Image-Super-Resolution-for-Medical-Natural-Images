import math


def session_counter_baseline(state):
    return {'step': state['step'], 'pending_validation': state['pending_validation'],
            'train_seconds': state['train_seconds'],
            'data_wait_seconds': state.get('data_wait_seconds', 0.)}


def session_counter_snapshot(state, baseline, input_totals):
    return {'start_step': baseline['step'],
            'start_validation_pending': baseline['pending_validation'],
            'updates': state['step'] - baseline['step'],
            'training_seconds': state['train_seconds'] - baseline['train_seconds'],
            'data_wait_seconds': state.get('data_wait_seconds', 0.) - baseline['data_wait_seconds'],
            'input_pipeline_worker_totals': dict(input_totals)}


def checkpoint_timing(saved):
    state = saved['state']
    session = saved.get('session_counters')
    wall = saved['session_wall_seconds']
    if session is not None:
        start = session['start_step']
        validation = [r for r in state['history'] if r['step'] > start
                      or (r['step'] == start and session['start_validation_pending'])]
        training = session['training_seconds']
        waiting = session['data_wait_seconds']
        scope = 'physical session deltas; worker stage times can overlap'
    elif not state['resume_chain']:
        validation = state['history']
        training = state['train_seconds']
        waiting = state.get('data_wait_seconds')
        scope = 'legacy fresh session counters'
    else:
        validation = []
        training = waiting = None
        scope = 'legacy resumed state has cumulative counters; per-session deltas unavailable'
    return {'session_wall_at_last_seconds': wall, 'training_block_seconds': training,
            'data_wait_seconds': waiting,
            'data_wait_fraction_of_wall': waiting / wall if waiting is not None and wall > 0 else None,
            'validation_seconds_sum': math.fsum(r['validation_seconds'] for r in validation) if training is not None else None,
            'counter_scope': scope, 'input_pipeline_worker_totals': session.get('input_pipeline_worker_totals') if session else None,
            'source': 'notebook counters, not a profiler or A/B benchmark',
            'training_block_scope': 'transfers, forward/backward/Adam plus host overhead; excludes waiting for batch',
            'data_wait_scope': 'blocked obtaining next batch; includes input pipeline and IPC',
            'worker_stage_scope': 'sum across delivered samples/workers; overlaps GPU and other workers, not a wall-time breakdown'}
