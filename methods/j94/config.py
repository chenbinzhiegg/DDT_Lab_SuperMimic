import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EGG_ROOT = (ROOT / '../DDT_Lab_EGG').resolve()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def load_design():
    return json.loads((ROOT / 'configs/j94-design.json').read_text())


def build_config():
    d = load_design()
    design_hash = sha256_file(ROOT / 'configs/j94-design.json')
    wl = list(range(0, 6)) + list(range(9, 33)) + [35]
    masked = [6, 7, 8, 33, 34]
    cfg = {
        'design_id': d['id'],
        'base_revision_expected': d['base_revision'],
        'design_sha256': design_hash,
        'baselines': {k: {'path': v[0], 'sha256': v[1]} for k, v in d['baselines'].items()},
        'egg': dict(d['egg'], root=str(EGG_ROOT)),
        'physics': {
            'dt_s': d['local']['physics_ms'] / 1000.0,
            'decimation': int(round(d['task']['control_ms'] / d['local']['physics_ms'])),
            'control_dt_s': d['task']['control_ms'] / 1000.0,
            'steps': int(round(d['task']['episode_s'] * 1000 / d['task']['control_ms'])),
            'substeps': int(round(d['task']['episode_s'] * 1000 / d['local']['physics_ms'])),
            'episode_s': float(d['task']['episode_s']),
            'kp': [float(v) for v in d['local']['kp']],
            'kd': [float(v) for v in d['local']['kd']],
            'wheel_cmd_limit_rad_s': float(d['local']['wheel_cmd_limit_rad_s']),
            'wheel_torque_Nm': float(d['local']['wheel_torque_Nm']),
            'leg_torque_Nm': float(d['local']['leg_torque_Nm']),
            'wheel_radius_m': 0.087,
            'nominal_speed_mps': float(d['task']['speed_mps']),
            'nominal_yaw_deg': float(d['task']['yaw_deg']),
            'nominal_go_ms': float(d['task']['nominal_go_ms']),
            'fixed_gains_all_episode': True,
        },
        'observation': {
            'dim': 36,
            'history': int(d['local']['history']),
            'whitelist_indices': wl,
            'masked_indices': masked,
            'phase_indices': [33, 34],
            'scale': [0.25] * 3 + [1.0] * 3 + [2.0, 2.0, 0.25] + [1.0] * 8 + [0.05] * 8 + [1.0] * 8 + [1.0, 1.0] + [2.0],
            'noise_halfwidth_physical': [0.2] * 3 + [0.05] * 3 + [0.0] * 3 + [0.01] * 8 + [1.5] * 8 + [0.0] * 10 + [0.02],
            'home_q': [0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0],
            'history_reset_fill': 'repeat_first_frame_10x',
            'gru_reset_to_zero': True,
            'yaw_estimator': 'integrate(dt * dot(gyro_scaled/0.25, -gravity_scaled/||gravity_scaled||)) from 0 at reset',
        },
        'intent': {
            'dim': 4,
            'fields': ['speed_mps', 'sin(target_rad - yaw_est_rad)', 'cos(target_rad - yaw_est_rad)', 'go_latch'],
            'go_nominal_ms': float(d['task']['nominal_go_ms']),
            'go_random_ms': [float(v) for v in d['train']['go_ms']],
            'no_go_fraction': float(d['train']['no_go_fraction']),
            'fixed_intent_fraction_after_1200_given_request': float(d['train']['fixed_intent_fraction_after_1200_given_request']),
            'fixed_intent_start_update': 1201,
        },
        'action': {
            'dim': int(d['local']['action_dim']),
            'tanh': True,
            'map': 'leg u -> center + half*(jnt_range)*u; wheel u -> 30*u (all inside model bounds)',
            'exploration_std': 0.1,
            'exploration_collection_only': True,
            'delay_default_train_steps': 0,
            'delay_test_values_steps': [0, 1, 2, 3],
            'delay_fifo_initial_ctrl': [0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0],
        },
        'policy': {
            'ref_encoder_hidden': [256, 256], 'task_encoder_hidden': [256, 256],
            'latent_dim': 32, 'latent_activation': 'tanh',
            'decoder_hidden': [256, 256], 'decoder_out': 8, 'output_activation': 'tanh',
            'gru_hidden': 64, 'activation': 'SiLU',
            'ref_future_frames': 10, 'ref_frame_dim': 18,
            'critic_hidden': [256, 256], 'critics': 2,
            'gradient_flow': {
                'task_interface_updates': ['task_encoder', 'shared_decoder'],
                'ref_interface_updates': ['ref_encoder', 'shared_decoder'],
                'world_model_requires_grad_during_actor': False,
                'critic_updates_separately': True,
                'design_note': '任务接口更新共享解码器为设计 3.2 明确允许的论文下游路径改动',
            },
            'export_removes': ['ref_encoder', 'world_model', 'critics'],
        },
        'world_model': {
            'state_dim': 44,
            'hidden': [512, 512, 512], 'activation': 'SiLU',
            'context_dim': 1, 'context_def': '(mu - 1)*10 (friction)',
            'fit_horizon': int(d['train']['world_horizon']), 'fit_batch': int(d['train']['world_batch']),
            'actor_horizon': int(d['train']['actor_horizon']), 'actor_batch': int(d['train']['actor_batch']),
            'lr': float(d['train']['learning_rate']),
            'gamma': float(d['train']['gamma']), 'lambda': float(d['train']['lambda']),
            'critic_epochs': int(d['train']['critic_epochs']), 'critic_minibatches': int(d['train']['critic_minibatches']),
            'heads': {
                'observation': 'analytic from s (no loss term)',
                'reward': 'analytic from predicted s, action, soft load head and soft event flags (no MSE loss term)',
                'termination': 'learned BCE',
                'load_aux': {'substep_loads_10x2': 'softplus nonneg, Huber on load/1000 N, weight 1',
                             'bearing_prob_2': 'sigmoid, BCE on substep >=5N fraction, weight 1',
                             'window_peak': 'softplus nonneg, Huber on peak/1000 N, weight 1'},
            },
            'normalization': 'state mean/std computed ONLY on 80% train split trajectories (fit/online buffers per rules)',
            'window_sampling': {'uniform': 0.5, 'liftoff': 0.25, 'first_touchdown_pm100ms': 0.25,
                                'fill_shortfall_with_uniform_and_log': True},
            'imag_start_sampling': {'go_to_liftoff': 0.25, 'pre_first_touchdown_0p2s': 0.25, 'uniform': 0.5,
                                    'exclude_terminal_next_states': True},
            'actor_optimizer': {'name': 'Adam', 'lr': float(d['train']['learning_rate']), 'betas': [0.9, 0.95],
                                'clip_global_norm': 1.0, 'clip_elementwise': 0.1},
            'wm_critic_optimizer': {'name': 'Adam', 'lr': float(d['train']['learning_rate']),
                                    'clip_global_norm': 1.0},
        },
        'reward': {
            'G_def': 'exp(-(e/s)^2)', 'P_def': 'max(e/s,0)^2',
            'always': {'tilt_G': [0.5, 12.0], 'action_smoothness': [-0.05], 'joint_limit_excess_sq': [-0.2]},
            'wait': {'forward_speed_G': [1.0, 0.2], 'pre_swing_P': [-2.0, 8.0, 5.0],
                     'unrequested_air_40ms_penalty_once': -10.0, 'terminate_on_unrequested_jump': True,
                     'ignore_initial_ground_settling': True},
            'flight': {'tilt_G': [0.5, 10.0], 'air_angle_P': [-0.3, 90.0, 10.0], 'first_valid_flight_only': True},
            'first_touchdown_once': {'angle_G': [8.0, 5.0], 'flight_duration_penalty_G': [4.0, 0.25, 0.05],
                                     'miss_or_timeout_penalty': -12.0, 'fall_penalty': -20.0},
            'post_touchdown': {'heading_G': [1.5, 5.0], 'yaw_rate_G': [0.5, 0.5], 'bilateral_support': 0.5,
                               'post_max_dev_P': [-2.0, 8.0, 5.0], 'peak_P': [-2.0, 1100.0, 250.0],
                               'up_vz_P': [-1.5, 0.20, 0.50]},
            'reflow_penalties': {'bilateral_reflow_once': -12.0, 'per_wheel_40ms_once': -12.0},
            'ref_tracking': {'scales': [0.25, 15.0, 1.0, 3.0, 0.15], 'weight': 1.0, 'interfaces': ['ref']},
            'no_go_episodes': 'only stable forward walking reward and zero unrequested jump penalty; no turn/jump bonus',
        },
        'termination': {'z_min_m': 0.25, 'up_min': 0.7, 'time_limit_bootstraps': True, 'rebound_never_terminates_early': True},
        'dataset': {
            'reference_seed': int(d['train']['reference_seed']),
            'sources': {'D43': 256, 'Dfixed': 256, 'C43': 256, 'walk_nojump': 256, 'A3': 128, 'B': 128},
            'total_episodes': 1280,
            'train_frac': 0.8, 'split_by_trajectory': True,
            'min_train_positives_per_jump_source': 32,
            'friction_range': [0.9, 1.1], 'std_noise_prob': 0.5,
            'inverse_pd': {'leg_torque_limit_Nm': 80.0, 'wheel_torque_limit_Nm': 12.0,
                           'clip_to_joint_range': True, 'saturated_imitation_weight': 0.25},
            'bc': {'batches': 2000, 'batch_size': 128, 'latent_weight': 0.1, 'saturated_weight': 0.25,
                   'lr': float(d['train']['learning_rate']), 'betas': [0.9, 0.95], 'use_nominal_go_only': True},
        },
        'training': {
            'seeds': list(d['train']['seeds']),
            'updates': int(d['train']['updates']),
            'initial_model_only_updates': int(d['train']['initial_model_only_updates']),
            'episodes_per_update': int(d['train']['episodes_per_update']),
            'online_episode_slots_per_run': int(d['train']['updates'] * d['train']['episodes_per_update']),
            'max_control_steps_per_run': 1800000,
            'replay_capacity': int(d['train']['replay_transitions']),
            'save_interval': int(d['train']['save_interval']), 'max_candidates': 12,
            'primary_arms': list(d['train']['primary_online_arms']),
            'optional_arm': d['train']['optional_arm'], 'noV_status': '待做（预算优先级第二，设计允许）',
            'interface_schedule': {'101_1000': {'task': 0.5, 'ref': 0.5},
                                   '1001_2000': {'task': 0.75, 'ref': 0.25},
                                   '2001_end': {'task': 1.0, 'ref': 0.0}},
            'curriculum': {
                '101_600': '原地直跳与前进直跳各半（目标角 0°）',
                '601_1200': '任务接口 0/45/90 均匀；全参考仅现有同目标通过片段（0/90），45° 只走任务接口',
                '1201_3000': '主攻 0.5 m/s +90°；有请求任务回合 20% 固定意图',
            },
            'snapshot_sampling': {'bins_s': 1.0, 'uniform_frac': 0.5, 'softmax_frac': 0.4, 'history_softmax_frac': 0.1,
                                  'softmax_scale': 25.0, 'prefix_replay': True},
            'r4': {'collect_only_first_updates': 100, 'bc_batches_per_update_after_100': 1, 'bc_batch_size': 128,
                   'uses_world_model': False, 'uses_bptt': False, 'new_expert_labels': False},
            'r1_replay': {'capacity': 120000, 'online_transitions_used_for_bc': False},
        },
        'scoring': {
            'dt_s': float(d['local']['physics_ms']) / 1000.0,
            'air_window_ms': list(d['local']['air_search_ms']),
            'load_threshold_N': float(d['local']['load_N']),
            'min_air_ms': float(d['local']['min_air_ms']),
            'max_gap_exclusive_ms': float(d['local']['max_gap_exclusive_ms']),
            'max_bilateral_reflight_ms': float(d['local']['max_bilateral_reflight_ms']),
            'max_peak_exclusive_N': float(d['local']['max_peak_exclusive_N']),
            'min_flex_exclusive_rad': float(d['local']['min_flex_exclusive_rad']),
            'air_deg': list(d['local']['air_deg']), 'final_deg': list(d['local']['final_deg']),
            'max_pre_deg': float(d['local']['max_pre_deg']), 'max_post_deg': float(d['local']['max_post_deg']),
            'forward_probe_ms_before_liftoff': list(d['local']['forward_probe_ms_before_liftoff']),
            'forward_mps': list(d['local']['forward_mps']),
            'z_min_exclusive_m': 0.25, 'up_min_exclusive': 0.7, 'final_z_exclusive_m': 0.40,
            'tail_window_ms': 200, 'tail_vz_max_exclusive_mps': 0.15,
            'angle_window_ms': 300,
            'prior_jump_ignore_before_ms': 500.0,
            't1_liftoff_unload_ms': 100,
            'nonwheel_contact_threshold_N': 5.0,
            'self_collision_status': 'untested (MuJoCo local model self-collision not separately enabled)',
        },
        'evaluation': {
            'development': d['development'],
            'final': {k: d['evaluation'][k] for k in ('clean', 'physics', 'sensors_1', 'sensors_2', 'combined')},
            'combined': {'gyro_bias_rad_s': [-0.05, 0.05], 'delay_steps_values': [0, 1, 2, 3], 'per_delay_count': 64},
            'causal': {
                'T1': {'seed': d['evaluation']['timing']['seed'], 'blocks': 64, 'go_ms': [420, 520, 620, None],
                       'min_requested_single_jump_in_delay': 173, 'requested_total': 192,
                       'delay_window_s': [0.25, 0.90], 'no_go_max_false': 0, 'no_go_total': 64,
                       'min_complete_blocks': 58, 'median_diff_window_ms': [120.0, 280.0]},
                'T2': {'seed': d['evaluation']['takeoff_load']['seed'], 'blocks': 64, 'go_ms': 520.0,
                       'torque_window_s': [0.80, 1.12], 'torque_fraction': 0.8,
                       'extension_threshold_rad': 0.10, 'consecutive_steps': 2,
                       'min_identifiable_pairs': 48, 'min_changed_pairs_ge_1_step': 32},
                'T3': {'seed': d['evaluation']['touchdown']['seed'], 'blocks': 64,
                       'air_unload_offset_ms': 160.0, 'vertical_kick_mps': [-0.25, 0.25],
                       'brake_opposite_min_rads': 2.0, 'brake_consecutive_steps': 2,
                       'replay_window_before_touch_ms': 200.0, 'replay_window_after_touch_ms': 400.0,
                       'min_touch_diff_ge_20ms_pairs': 48, 'min_same_dir_ge_20ms_fraction_of_ident': 2.0 / 3.0},
            },
            'freeze': {
                'min_pass_per_primary_group': int(d['evaluation']['min_pass_per_primary_group']),
                'max_retap': int(d['evaluation']['max_retap']),
                'max_bilateral_reflight': int(d['evaluation']['max_bilateral_reflight']),
                'max_gap_timeout_episodes': 0, 'max_fall': 0, 'max_early_reset': 0, 'max_nonfinite': 0,
            },
            'bootstrap': {'seed': int(d['evaluation']['bootstrap_seed']), 'repeats': int(d['evaluation']['bootstrap_repeats']),
                          'noninferiority_margin': -0.05, 'noise_groups': ['sensors_1', 'sensors_2'], 'equal_weight': True},
            'extra_dev_fixed_intent': {'seed': 42, 'count': 256},
            'legacy_repro_seed': 99300,
        },
        'paths': {
            'root': 'experiments/J94-v1',
            'weights_local_only': True,
        },
    }
    # consistency assertions (fail loudly rather than silently defaulting)
    assert len(cfg['observation']['scale']) == 36 and len(cfg['observation']['noise_halfwidth_physical']) == 36
    assert len(wl) + len(masked) == 36 and not (set(wl) & set(masked))
    assert cfg['training']['online_episode_slots_per_run'] == 12000
    assert cfg['dataset']['total_episodes'] == 1280
    cfg['config_sha256'] = sha256_obj(cfg)
    return cfg


def verify_baseline_hashes(cfg):
    out = {}
    for key, info in cfg['baselines'].items():
        p = ROOT / info['path']
        ok = p.exists()
        h = sha256_file(p) if ok else None
        out[key] = {'path': str(p.relative_to(ROOT)), 'expected': info['sha256'], 'actual': h,
                    'exists': ok, 'hash_match': h == info['sha256']}
    ep = Path(cfg['egg']['root']) / 'logs/np3o/d1h_e08/1798472399645b/dev/average.pt'
    eh = sha256_file(ep) if ep.exists() else None
    out['EGG_B3'] = {'path': str(ep), 'expected': cfg['egg']['sha256'], 'actual': eh, 'exists': ep.exists(),
                     'hash_match': eh == cfg['egg']['sha256']}
    protocol = json.loads((EGG_ROOT / 'docs/spin90/benchmark/protocol.json').read_text())
    out['EGG_protocol'] = {'expected_revision': cfg['egg']['revision'], 'actual_revision': protocol['revision'],
                           'revision_match': protocol['revision'] == cfg['egg']['revision'],
                           'hash_match': protocol['revision'] == cfg['egg']['revision']}
    try:
        head = subprocess.check_output(['git', '-C', str(EGG_ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        diff = subprocess.check_output(['git', '-C', str(EGG_ROOT), 'diff', '--name-only', cfg['egg']['revision'], head, '--', 'scripts/np3o/eval_spin30.py', 'scripts/np3o/spin30_policy.py', 'source/ddt_lab/ddt_lab/tasks/manager_based/locomotion/robots/d1h/jump_spin30_env_cfg.py', 'scripts/np3o', 'source/ddt_lab'], text=True).strip()
        out['EGG_git_head'] = {'actual': head, 'hash_match': (diff == '')}
        out['EGG_eval_files_diff_from_frozen'] = diff.splitlines() if diff else []
    except Exception as e:
        out['EGG_git_error'] = str(e)
    return out
