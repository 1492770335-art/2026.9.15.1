"""Publish measured intermediate results without overwriting the final-model score."""
from pathlib import Path
import json
import numpy as np

from common import sufficient_statistics, score_statistics, write_json


def main():
    release = Path(__file__).resolve().parents[1]
    repo = release.parents[2]
    scratch = repo/'local_runs/k16_full20_predictions'
    prior = repo/'local_runs/source_rebuild/causal_16d_best/src'
    cache = prior/'artifacts/joint_transformer/cache'
    total = np.zeros((6, 3), dtype=np.float64)
    for day in range(16, 20):
        p = np.load(scratch/f'prediction_sequence_{day:02d}.npy')
        y = np.load(cache/f'day_{day:02d}_y.npy')
        total += sufficient_statistics(p, y)
    score = score_statistics(total)
    original = json.loads((prior/'artifacts/project_restart_k16_reproduction/results.json').read_text())
    official = original['check']['pooled_official']
    if official != dict(corr0=round(score['Y1'], 4), corr1=round(score['Y2'], 4),
                        corr2=round(score['Y3'], 4), score=score['score_official_4dp']):
        raise ValueError('Four-day score differs from original official evaluation')
    write_json(release/'results/k16_validation_16d_4d.json', {
        'status': 'MEASURED_INTERMEDIATE_COMPONENT', 'model': 'rebuilt_original_k16_9member',
        'train_dates': list(range(16)), 'evaluation_dates': list(range(16, 20)),
        'scope': 'out_of_sample_by_date', 'official_4day_evaluation': official, **score,
        'not_settled_pair_rank_teacher': True})
    full = json.loads((release/'results/k16_16d_full20/score.json').read_text())
    resource = json.loads((release/'results/k16_16d_full20/resource_benchmark.json').read_text())
    report = ('# K16基础组件：实际完整评测\n\n'
        '这不是最终最佳组合，也不是20天重训模型。模型仅使用公开数据日期0–15训练。'
        '完整评测调用从题目压缩包提取的原始Evaluator，20天无抽样、无删日。\n\n'
        '| 口径 | 行数 | Y1 | Y2 | Y3 | 未舍入综合分 | 四位小数 |\n'
        '|---|---:|---:|---:|---:|---:|---:|\n')
    for name, row in [('16天训练、全部20天评测（混合训练内/样本外）', full),
                      ('16天训练、后4天验证', score)]:
        report += f"| {name} | {row['rows']} | {row['Y1']:.10f} | {row['Y2']:.10f} | {row['Y3']:.10f} | {row['score_unrounded']!r} | {row['score_official_4dp']:.4f} |\n"
    report += (f"\n官方评测总耗时 {resource['official_evaluate_wall_seconds']:.3f} 秒。三个目标合计单步平均 "
        f"{resource['all_three_targets_observed_tick_ms_mean']:.3f} ms，P95 "
        f"{resource['all_three_targets_observed_tick_ms_p95']:.3f} ms，P99 "
        f"{resource['all_three_targets_observed_tick_ms_p99']:.3f} ms。计时含观察器开销。"
        f"进程采样峰值RSS {resource['peak_process_rss_sampled_bytes']/2**30:.3f} GiB；"
        f"PyTorch峰值分配显存 {resource['cuda_max_allocated_bytes']/2**20:.2f} MiB。\n\n"
        '20天逐日结果见results/k16_16d_full20/daily_scores.csv。'
        '完整组合的final_score.json保持未运行，禁止用这里的基础组件成绩代替最终交付成绩。\n')
    (release/'reports/K16_MEASURED_RESULTS.md').write_text(report, encoding='utf-8', newline='\n')
    print(json.dumps(score, indent=2))


if __name__ == '__main__':
    main()
