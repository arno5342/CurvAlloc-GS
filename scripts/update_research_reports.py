"""Generate result tables from structured experiment records, retaining prose."""
import csv
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
START, END = '<!-- GENERATED_RESULTS_START -->', '<!-- GENERATED_RESULTS_END -->'


def update(path, body):
    source = path.read_text()
    block = START + '\n' + body.rstrip() + '\n' + END
    if START in source:
        before, _, rest = source.partition(START)
        _, found, after = rest.partition(END)
        if not found:
            raise ValueError('Unclosed generated report block')
        source = before + block + after
    else:
        source = source.rstrip() + '\n\n' + block + '\n'
    path.write_text(source)


def header():
    return ['| 配置 | 次数 | PSNR↑ | SSIM↑ | LPIPS↓ | Anchor | MEM / PLY MB↓ |',
            '|---|---:|---:|---:|---:|---:|---:|']


def row(group, run, values):
    return '| {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.2f} | {:.6f} |'.format(
        group, run, *(float(values[k]) for k in ('PSNR', 'SSIM', 'LPIPS', 'anchors', 'ply_MB')))


def main():
    with (ROOT/'output/hico_study_20261106/all_results.csv').open() as stream:
        historical = list(csv.DictReader(stream))
    lines = ['## 五、此前每次实验与均值', '', *header()]
    lines += [row(r['group'], '均值' if r['run'] == 'MEAN' else r['run'], r) for r in historical]
    lines += ['', '配置 A-E 对应上文，数值直接取自落盘 CSV，MEM 只计 PLY。', '',
              '## 六、结论', '',
              '保留 B（CAP + 保护 + 精调）作为强压缩路线，保留 C（无 CAP + CLCA）作为较高质量路线。'
              'D/E 没有实现预期质量补偿，暂不默认采用。历史 30.7178 与本批 CAP 30.6269 的差异仍需审计，不能用历史最佳均值替代新结果。']
    update(ROOT/'HICO_CAP_PLAN_AND_RESULTS_20261106.md', '\n'.join(lines))
    lines = ['## 本轮逐次结果与均值（自动读取已完成审计的记录）', '']
    completed = 0
    for directory in sorted((ROOT/'output').glob('capclca_20261107_*')):
        path = directory/'FINISHED.json'
        if not path.exists():
            continue
        finish = json.loads(path.read_text())
        if finish['completed'] != 4 or finish['failed']:
            lines += [f'### {directory.name}', '', '未通过四次完整审计，不计入正式均值。', '']
            continue
        values = json.loads((directory/'results.json').read_text())
        commit = json.loads((directory/'code_git.json').read_text())['commit']
        label = directory.name.removeprefix('capclca_20261107_')
        lines += [f'### {label}', '', f'代码版本：`{commit}`。', '', *header()]
        lines += [row(label, r['run'], r) for r in values['runs']]
        lines += [row(label, '四次均值', values['mean'])]
        sd = statistics.stdev(r['PSNR'] for r in values['runs'])
        lines += ['', f'PSNR 样本标准差：{sd:.6f} dB。', '']
        completed += 4
    lines += [f'已通过正式审计：{completed} 次。短测试不进入上述统计；未完成阶段不预填结果。']
    update(ROOT/'CAP_CLCA_RESEARCH_PLAN_20261107.md', '\n'.join(lines))


if __name__ == '__main__':
    main()
