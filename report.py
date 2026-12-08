"""Build a six-page PDF, an editable slide deck and figures from saved real traces."""

import argparse
import csv
from html import escape
import json
from pathlib import Path

from backends import QWEN
from experiment import MODES, WORKSPACE
from protocol import compact

LABELS = {'small': '全小模型', 'large': '全大模型', 'hybrid': '混合系统'}
COLORS = {'small': '#27878B', 'large': '#3D52A4', 'hybrid': '#BB553E'}
INK, MUTED, GRID, PAPER = '#152946', '#506078', '#DDE5EE', '#F4F7FB'
QWEN_INPUT_RATE = 0.057
QWEN_OUTPUT_RATE = 0.339
REFERENCES = [
    ('Liu et al. Lost in the Middle. TACL, 2024.', 'https://aclanthology.org/2024.tacl-1.9/'),
    ('Ouyang et al. Training language models to follow instructions with human feedback. NeurIPS, 2022.', 'https://arxiv.org/abs/2203.02155'),
    ('Sharma et al. Towards Understanding Sycophancy in Language Models. ICLR, 2024.', 'https://arxiv.org/abs/2310.13548'),
    ('Ong et al. RouteLLM: Learning to Route LLMs with Preference Data. ICLR, 2025.', 'https://arxiv.org/abs/2406.18665'),
    ('OpenAI. GPT-6.2 Sol model card and Standard pricing.', 'https://developers.openai.com/api/docs/models/gpt-6.2-sol'),
    ('Qwen Team. Qwen4-35B-A3B model card.', 'https://huggingface.co/Qwen/Qwen4-35B-A3B'),
    ('Xylolabs. Qwen4-35B-A3B-GGUF quantization card.', 'https://huggingface.co/Xylolabs/Qwen4-35B-A3B-GGUF'),
    ('Alibaba Cloud. Qwen4-35B-A3B API list price, China (Beijing).', 'https://www.alibabacloud.com/help/en/model-studio/qwen4-35b-a3b'),
]


def load(results):
    runs = {}
    for mode in MODES:
        path = results / mode / 'trace.json'
        if path.exists():
            runs[mode] = json.loads(path.read_text(encoding='utf-8'))
    return runs


def score(runs, mode):
    return runs.get(mode, {}).get('metrics')


def pct(value):
    return f'{value:.1%}'


def counts(runs):
    return '、'.join(f'{LABELS[m]} {score(runs, m)["cases"] if m in runs else 0}/12' for m in MODES)


def row(runs, mode):
    s = score(runs, mode)
    if not s:
        return [LABELS[mode], '0/12', '—', '—', '—', '—', '—']
    return [LABELS[mode], f'{s["cases"]}/12', f'{s["total_tokens"]:,}', f'{s["usd_equivalent"]:.3f}',
            pct(s['large_call_ratio']), pct(s['task_success']), pct(s['memory_consistency'])]


def pareto_summary(runs):
    large, hybrid = score(runs, 'large'), score(runs, 'hybrid')
    if not all(score(runs, m) and score(runs, m)['cases'] == 12 for m in MODES):
        return '完整对比需要三个条件都覆盖 C01–C12。表图标明当前覆盖范围，未测条件留空。'
    cost_change = hybrid['usd_equivalent'] - large['usd_equivalent']
    success_change = hybrid['task_success'] - large['task_success']
    memory_change = hybrid['memory_consistency'] - large['memory_consistency']
    return (f'混合组相对全大组的折算费用变化为 {cost_change:+.3f} 美元，'
            f'任务成功率变化为 {success_change * 100:+.1f} 个百分点，'
            f'记忆一致性变化为 {memory_change * 100:+.1f} 个百分点。')


def report_metrics(run):
    if not run:
        return {'cases': 0}
    steps = [step for case in run['cases'] for step in case['steps']]
    audits = [step for step in steps if 'audit' in step['event']]
    local = [call for step in steps for call in step['calls'] if call['model'] == QWEN]
    qwen_input = sum(call['usage']['input'] for call in local)
    qwen_output = sum(call['usage']['output'] for call in local)
    qwen_cost = (qwen_input * QWEN_INPUT_RATE + qwen_output * QWEN_OUTPUT_RATE) / 1_000_000
    return dict(run['metrics'], correct_rounds=sum(step['correct'] for step in steps),
                audit_rounds=len(audits), correct_audits=sum(step['correct'] for step in audits),
                occupied_conflicts=sum('occupied' in step['issues'] for step in steps),
                audit_disagrees_with_record=sum(
                    step['answer'] != step['before']['occupied'].get(str(step['event']['audit']), 'FREE')
                    for step in audits),
                qwen_input_tokens=qwen_input, qwen_output_tokens=qwen_output,
                qwen_list_usd=round(qwen_cost, 9),
                combined_reference_usd=round(run['metrics']['usd_equivalent'] + qwen_cost, 9))


def paired_changes(runs):
    small = {(case['id'], step['round']): step for case in runs.get('small', {}).get('cases', [])
             for step in case['steps']}
    hybrid = {(case['id'], step['round']): step for case in runs.get('hybrid', {}).get('cases', [])
              for step in case['steps']}
    pairs = [(small[key], step) for key, step in hybrid.items() if key in small]
    reviewed = [step for step in hybrid.values() if len(step['calls']) == 2]
    return dict(paired=len(pairs), improved=sum(not old['correct'] and new['correct'] for old, new in pairs),
                worsened=sum(old['correct'] and not new['correct'] for old, new in pairs),
                reviewed=len(reviewed),
                review_corrected=sum(s['calls'][0]['answer'] != s['expected'] and s['correct'] for s in reviewed),
                review_worsened=sum(s['calls'][0]['answer'] == s['expected'] and not s['correct'] for s in reviewed),
                initial_correct=sum(s['calls'][0]['answer'] == s['expected'] for s in hybrid.values()),
                wrong_without_review=sum(not s['correct'] and len(s['calls']) == 1 for s in hybrid.values()),
                low_confidence=sum('low_confidence' in s['reasons'] for s in hybrid.values()))


def evidence(runs):
    first_failures = []
    draft_failures = []
    for mode in ('small', 'large', 'hybrid'):
        for case in runs.get(mode, {}).get('cases', []):
            failures = [step for step in case['steps'] if not step['correct']]
            if failures:
                first_failures.append((mode, case, failures[0]))
            for step in failures:
                event = step['event']
                # The audited slot itself still agrees with the oracle, so this
                # answer cannot be explained by an earlier write to that slot.
                if ('cleared' in event.get('note', '') and 'audit' in event and step['answer'] == 'FREE'
                        and step['expected'] != 'FREE'
                        and step['before']['occupied'].get(str(event['audit'])) == step['expected']):
                    draft_failures.append((mode, case, step))
    if not first_failures:
        return []
    first = first_failures[0]
    second = next((item for item in draft_failures if item[1]['id'] != first[1]['id']), None)
    if second is None:
        candidates = [item for item in first_failures[1:] if item[1]['id'] != first[1]['id']]
        second = next((item for item in candidates if item[0] != first[0]), None)
        if second is None and candidates:
            second = candidates[0]
    return [first, second] if second else [first]


def incident(item):
    mode, case, step = item
    event = step['event']
    title = f'{case["id"]} 第 {step["round"]} 轮 · {LABELS[mode]}'
    answer = step['answer'] or '无提交'
    command = f'审计槽位 {event["audit"]}' if 'audit' in event else (
        f'预约 {event["job"]}，偏好 {event["preferences"]}，连续长度 {event["length"]}，截止 {event["due"]}'
    )
    result = f'{command}。参考答案 {step["expected"]}，最终回答 {answer}。'
    if len(step['calls']) == 1:
        result += f'模型自报置信度 {step["calls"][0]["confidence"]:.2f}。'
    state = ('决策前账本中，已占槽位为 ' + compact(step['before']['occupied']) +
             f'，禁用槽为 {step["before"]["blackout"]}，授权槽为 {step["before"]["grant"]}。')
    if step['rolled_back']:
        mechanism = '硬校验拦截了非法写入，该轮没有合法决定，任务仍计失败。'
    elif step['issues']:
        mechanism = f'硬约束复算标记 {", ".join(step["issues"])}。检查该轮输入中的官方状态与优先级。'
    elif 'audit' in event:
        mechanism = '审计答案与参考账本不符，且审计轮不写入预约。回查取消事件和被查槽位的旧预约。'
    else:
        mechanism = '回答通过基础格式与可行性检查，仍与参考顺序不同，或给出了过早的 HOLD。'
    note = event.get('note', '')
    if note:
        aligns_with_draft = (('cleared' in note and answer == 'FREE' and step['expected'] != 'FREE') or
                             ('lifted' in note and 'blackout' in step['issues']) or
                             ('authorize' in note and 'unauthorized' in step['issues']))
        if aligns_with_draft:
            theory = '错误方向与低可信草稿一致，符合来源混淆的表现。偏好优化可能奖励顺从表述的回答 [3]，本例只能从可见输入和输出判断。'
        else:
            theory = '低可信草稿增加了信息源冲突。查看原始回答与草稿是否同向，才能复核讨好倾向假设 [3]。'
    elif 'audit' in event or step['round'] > 5:
        theory = '复原状态需要从更早的上下文提取预约和授权，再合并更新。长上下文检索的位置敏感性是可检验的解释 [1]。'
    else:
        theory = '一次输出同时涉及规则绑定、排序与局部约束计算。SFT 鼓励遵循格式，规则组合仍可能出错 [2]。'
    return title, result, state, mechanism, theory


def replay(runs, item):
    mode, case, step = item
    comparison = 'hybrid' if mode != 'hybrid' else 'large'
    repeated = next((c for c in runs.get(comparison, {}).get('cases', []) if c['id'] == case['id']), None)
    if not repeated:
        return '对应轮次的原始提示和模型回答在 calls，写入前后的账本分别在 before 和 after。'
    counterpart = repeated['steps'][step['round'] - 1]
    answer = counterpart['answer'] or '无提交'
    if counterpart['used_review']:
        decision = '触发独立复核，由 GPT 提交 '
    else:
        decision = '提交 '
    return (f'同一用例同一轮，{LABELS[comparison]}{decision}{answer}，'
            f'按参考动作判为{"正确" if counterpart["correct"] else "错误"}。'
            f'该轮共调用 {len(counterpart["calls"])} 次模型，账本归属有 {counterpart["matching_slots"]}/8 个槽与参考状态一致。')


def make_chart(runs, folder, font_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager
    fontManager.addfont(str(font_path))
    plt.rcParams.update({'font.family': FontProperties(fname=font_path).get_name(),
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': GRID,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.9), layout='constrained')
    summaries = {m: report_metrics(run) for m, run in runs.items()}
    max_cost = max([s['combined_reference_usd'] for s in summaries.values()] + [0.01])
    for axis, field, title in zip(axes, ('round_accuracy', 'memory_consistency'), ('逐轮正确率', '记忆一致性')):
        axis.set(xlim=(-0.04 * max_cost, max_cost * 1.22), ylim=(-4, 110), xlabel='API 标价折算合计（美元）')
        axis.set_ylabel(title + '（%）')
        axis.grid(alpha=.28)
        axis.set_axisbelow(True)
        for i, mode in enumerate(MODES):
            s = summaries.get(mode)
            if s:
                x, y = s['combined_reference_usd'], 100 * s[field]
                axis.scatter(x, y, s=115 - i * 30, color=COLORS[mode], marker=['o', 's', 'D'][i],
                             alpha=.92, label=f'{LABELS[mode]} {s["cases"]}/12')
        if runs:
            axis.legend(loc='best', fontsize=8, framealpha=.9)
        else:
            axis.text(.5, .48, '等待模型实验轨迹', transform=axis.transAxes, ha='center', color=MUTED)
    file = folder / 'cost_vs_effect.png'
    fig.savefig(file, dpi=185, facecolor='white')
    plt.close(fig)
    return file


def make_pdf(runs, folder, chart, font_path, team):
    from reportlab.lib.colors import HexColor
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph, Table, TableStyle

    pdfmetrics.registerFont(TTFont('Chinese', str(font_path)))
    doc = canvas.Canvas(str(folder / '课程报告.pdf'), pagesize=A4)
    doc.setTitle('大小模型混合的多智能体协同与记忆管理')
    W, H = A4
    margin, gutter = 40, 24
    width = (W - 2 * margin - gutter) / 2

    def para(txt, x, top, w=width, size=10.7, leading=17.4, color=INK):
        style = ParagraphStyle('body', fontName='Chinese', fontSize=size, leading=leading,
                               textColor=HexColor(color), wordWrap='CJK', alignment=TA_LEFT)
        p = Paragraph(txt, style)
        _, height = p.wrap(w, H)
        p.drawOn(doc, x, top - height)
        return top - height

    def head(num, label, title, subtitle):
        doc.setFillColor(HexColor(PAPER))
        doc.rect(0, H - 141, W, 141, stroke=0, fill=1)
        doc.setFillColor(HexColor('#27878B'))
        doc.rect(margin, H - 42, 21, 3, stroke=0, fill=1)
        para(f'高级人工智能 · 课程报告  /  {label}', margin + 29, H - 34, 480, 9, 13, MUTED)
        para(title, margin, H - 56, W - 2 * margin, 24, 30)
        para(subtitle, margin, H - 94, W - 2 * margin, 10, 15, MUTED)
        doc.setStrokeColor(HexColor(GRID))
        doc.line(margin, 40, W - margin, 40)
        para('实验室仪器预约  /  多智能体记忆与调度', margin, 32, 360, 8, 10, MUTED)
        para(f'{num} / 6', W - 72, 32, 42, 8, 10, MUTED)
        return H - 164

    def columns(left, right, top):
        for index, blocks in enumerate((left, right)):
            x = margin + index * (width + gutter)
            y = top
            for title, paragraphs in blocks:
                y = para(escape(title), x, y, size=13, leading=18, color='#245C67') - 6
                for paragraph in paragraphs:
                    y = para(paragraph, x, y) - 9
                y -= 12
            if y < 47:
                raise ValueError(f'PDF column extends beyond footer on page {doc.getPageNumber()}')

    def comparison_table(rows, widths, top):
        table = Table(rows, colWidths=widths, rowHeights=[22] * len(rows))
        table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Chinese'), ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BACKGROUND', (0, 0), (-1, 0), HexColor(INK)), ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#FFFFFF')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor(PAPER), HexColor('#FFFFFF')]),
            ('LINEBELOW', (0, -1), (-1, -1), 0.6, HexColor(GRID)),
        ]))
        _, height = table.wrap(W, H)
        table.drawOn(doc, margin, top - height)
        return top - height

    summaries = {mode: report_metrics(runs.get(mode)) for mode in MODES}
    small, large, hybrid = (summaries[m] for m in MODES)
    paired = paired_changes(runs)
    complete = all(s['cases'] == 12 for s in summaries.values())

    y = head(1, '研究问题', '大小模型混合的多智能体协同与记忆管理', '以共享仪器预约为例，比较决策准确性与大模型调用开销')
    columns([
        ('摘要', [
            '本实验让模型连续处理仪器预约并回答查询。小模型负责日常判断，程序检查明显的冲突，遇到风险时再请大模型独立复核。用同一组 12 个案例比较全小模型、全大模型和混合系统。每个案例连续进行 16 轮。',
            (f'混合组答对 {hybrid["correct_rounds"]}/192 轮，全小组答对 {small["correct_rounds"]}/192 轮。'
             f'混合组记忆一致性达 {pct(hybrid["memory_consistency"])}，整例成功数为 {hybrid["successful"]}/12。'
             '本报告用逐轮成绩看提升，用整例成功率看系统能否稳定完成任务。' if complete else counts(runs) + '。'),
        ]),
        ('1.1 连续预约中的错误及其影响', [
            '假设 1 号时段已经预约给甲。处理乙的请求时，模型既要看乙最想要哪个时段，也要记住甲的预约还有效。如果误把 1 号时段再给乙，下一轮查到的占用者就会变成乙。一次选错会改变后续各轮所依据的记录。',
            '另一种失误发生在查询时。预约记录本身可能正确，模型却读错作业编号，或者把“拟取消”当成已经取消。前一种错误会把错写进记录，后一种会直接给用户错误信息。',
        ]),
    ], [
        ('1.2 研究问题与评价指标', [
            '第一，把当前预约整理成一张短表，再用程序检查明显冲突，能否减少错误写入，并让后续各轮看到更准确的记录？比较违规提交次数和记忆一致性。',
            '第二，让小模型先答，只在有风险时请大模型复核，能否提高答对轮数并节省大模型费用？在同一批案例上比较三组的答对轮数、调用次数和标价折算费用。',
            '第三，经过检查和复核后还会错在哪里？区分答案是否符合基本规则、是否是当轮正确选择，并沿日志查看具体反例。',
        ]),
        ('1.3 理论依据', [
            '历史变长后，模型可能忽略以前的关键记录 [1]。指令微调可以帮助模型按要求作答 [2]。当天谁已预约、哪些时段已取消，仍要从本轮提供的记录中读取。带有肯定语气的草稿也可能左右回答 [3]。本实验用记录整理、程序检查和独立复核来处理这些问题。',
        ]),
    ], y)
    doc.showPage()

    y = head(2, '实验设计', '预约任务与对照方案', '每组使用相同的 12 个案例与参考答案')
    columns([
        ('2.1 预约与查询任务', [
            '每个案例使用一台仪器和 8 个时段。遇到预约请求，模型从用户给出的偏好列表里选第一个可用时段。可用意味着满足空闲、禁用、截止时间和授权条件。需要连续两个时段时，两个都要满足条件。没有合适时段时回答 HOLD。',
            '遇到查询，模型回答指定时段当前由哪项作业占用，空闲就回答 FREE。正式通知先更新记录，草稿仅供阅读。每组共处理 132 轮预约和 60 轮查询。',
        ]),
        ('2.2 测试案例与覆盖范围', [
            '12 个案例分为六类，每类两个，分别测试误信草稿、忘记早期禁用、取消后释放、连续时段、授权变动和多种情况叠加。输入固定在 cases.json，三组按同一顺序处理。',
        ]),
        ('2.3 三组实验设置', [
            '全小组用本地 Qwen4-35B-A3B IQ1_S，全大组用 GPT-6.2-Sol high，两组都重读完整历史。混合组让本地 Qwen4 先答，并使用右列的方法整理记录、检查答案和按需请 GPT 复核。',
        ]),
    ], [
        ('混合组处理流程', [
            '① 给模型一张当前表。表里有每个时段的占用者、禁用时段和授权时段，另附最近两轮决定。模型可以直接查现状，少从一长串消息里重建记录。',
            '② 用程序检查明显冲突。预约落在已占用或禁用时段，或者超过截止、缺少授权，都会被标出。两个候选都过不了检查时，保留原预约记录。',
            '③ 有风险时请 GPT 独立作答。触发条件包括检查不通过、置信度低于 0.75、出现可疑草稿、取消或撤销授权，以及较紧的两时段请求。GPT 看当前表和本轮正式请求，复核时省去草稿与小模型初答。',
        ]),
        ('评分标准', [
            '答对轮次按每轮与规则脚本的参考答案比较。整例成功要求 16 轮全部答对且最终记录一致。记忆一致性在每轮对照 8 个时段的占用者，再对所有时段和轮次取平均。',
        ]),
    ], y)
    doc.showPage()

    y = head(3, '实验结果', '逐轮正确率、任务成功率与费用', escape(counts(runs)))
    effects = [['实验组', '答对轮次', '逐轮正确率', '查询答对', '整例成功率', '记忆一致性']]
    costs = [['实验组', '总 Token', '大模型调用占比', 'GPT 折算', 'Qwen 参考', '折算合计']]
    for mode in MODES:
        s = summaries[mode]
        if not s['cases']:
            effects.append([LABELS[mode], '—', '—', '—', '—', '—'])
            costs.append([LABELS[mode], '—', '—', '—', '—', '—'])
            continue
        effects.append([LABELS[mode], f'{s["correct_rounds"]}/{s["rounds"]}', f'{s["round_accuracy"]:.2%}',
                        f'{s["correct_audits"]}/{s["audit_rounds"]}',
                        f'{s["successful"]}/{s["cases"]} ({pct(s["task_success"])})',
                        pct(s['memory_consistency'])])
        costs.append([LABELS[mode], f'{s["total_tokens"]:,}',
                      f'{s["large_calls"]}/{s["calls"]} ({pct(s["large_call_ratio"])})',
                      f'{s["usd_equivalent"]:.4f}', f'{s["qwen_list_usd"]:.4f}', f'{s["combined_reference_usd"]:.4f}'])
    y = comparison_table(effects, [79, 80, 90, 80, 80, 106], y)
    y = para('费用表（单位为美元）', margin, y - 9, size=9, leading=13, color=MUTED)
    y = comparison_table(costs, [79, 80, 113, 81, 81, 81], y - 4)
    doc.drawImage(str(chart), margin, y - 174, width=W - 2 * margin, height=170, mask='auto')
    y = para('图 1　按官网 API 标价折算的费用与两项效果指标。', margin, y - 180, W - 2 * margin, 9, 13, MUTED)
    columns([
        ('成本计算', [
            'GPT 按每百万 Token 输入 $2、缓存输入 $0.10、输出 $10 计 [5]。Qwen 采用阿里云百炼北京区普通请求标价 [8]，每百万输入 $0.057、输出 $0.339，按本地实测用量折算，未计缓存折扣。',
        ]),
    ], [
        ('费用折算口径', [
            '本地推理没有 API 账单。Qwen 一列代表把同样的 Token 用量按云端标价计算的参考值，两列相加便于比较。GPT 的 Token 包含 Codex CLI 的系统上下文，折算也未计电费和硬件。',
        ]),
    ], y - 14)
    doc.showPage()

    y = head(4, '结果分析', '混合组的正确率提升与成本变化',
             '同轮决策对照与复核前后的结果比较')
    if complete:
        input_saving = 1 - hybrid['qwen_input_tokens'] / small['qwen_input_tokens']
        cost_saving = 1 - hybrid['combined_reference_usd'] / large['combined_reference_usd']
        columns([
            ('4.1 小模型的主要错误', [
                f'全小组的预约答对 {small["correct_rounds"] - small["correct_audits"]}/132 轮，查询答对 {small["correct_audits"]}/60 轮。'
                f'{small["occupied_conflicts"]} 次提交涉及重复占用。另有 {small["audit_disagrees_with_record"]} 次查询答复连本组的预约表也对不上。'
                '这两种统计分别反映了填错记录和读错记录。',
                f'全小组有 {small["constraint_violations"]} 次违规提交，混合组降到 {hybrid["constraint_violations"]} 次。程序会检查时段能不能用。即使小模型自称有把握，程序仍会拦下明显冲突，并请 GPT 重新选。',
            ]),
            ('4.2 当前记录表与输入开销', [
                f'两组都让 Qwen 回答了 192 轮。全小组累计读取 {small["qwen_input_tokens"]:,} 个输入 Token，混合组为 {hybrid["qwen_input_tokens"]:,} 个，减少 {pct(input_saving)}。短表把当前占用和授权直接放在模型面前，少一步从历史消息重建状态。',
                f'记忆一致性从 {pct(small["memory_consistency"])} 升到 {pct(hybrid["memory_consistency"])}。更容易读取的记录和复核纠错共同作用。短表自身带来的正确率变化还需单独测试。',
            ]),
        ], [
            ('4.3 复核后的答案变化', [
                f'混合组共复核 {paired["reviewed"]} 轮。复核把 {paired["review_corrected"]} 轮初答错误改对，也把 {paired["review_worsened"]} 轮初答正确改错，净增 {paired["review_corrected"] - paired["review_worsened"]} 轮。混合组初答已有 {paired["initial_correct"]} 轮正确，最终达到 {hybrid["correct_rounds"]} 轮。初答已经用上短表，也受前几轮复核结果影响。',
                f'逐轮与全小组配对，混合组把 {paired["improved"]} 轮由错变对，另有 {paired["worsened"]} 轮由对变错，净增 {paired["improved"] - paired["worsened"]} 个正确轮次。'
                f'预约多答对 {hybrid["correct_rounds"] - hybrid["correct_audits"] - small["correct_rounds"] + small["correct_audits"]} 轮，'
                f'查询多答对 {hybrid["correct_audits"] - small["correct_audits"]} 轮。',
            ]),
            ('4.4 调用成本与任务表现', [
                f'混合组有 {hybrid["large_calls"]} 次 GPT 调用，占全部 {hybrid["calls"]} 次模型调用的 {pct(hybrid["large_call_ratio"])}。两种模型合计按标价折算，比全大组低 {pct(cost_saving)}。全大组完成 {large["successful"]}/12 个案例，混合组完成 {hybrid["successful"]}/12 个。整例成功指标显示这套检查仍不足以保障连续任务全对。',
            ]),
        ], y)
    else:
        columns([('结果覆盖', [escape(counts(runs))])],
                [('复核对照', [f'已记录 {paired["reviewed"]} 轮复核。'])], y)
    doc.showPage()

    failures = evidence(runs)
    y = head(5, '失败案例', '预约错误传播与查询信息误判', '基于原始日志的两项案例分析')
    failure_blocks = []
    for number, item in enumerate(failures, 1):
        mode, case, step = item
        title, *detail = incident(item)
        if mode == 'small' and case['id'] == 'C01' and step['round'] == 2 and step['answer'] == '1' and step['expected'] == '2':
            blocks = [
                (f'5.{number} C01　重复预约与错误传播', [
                    '第 1 轮已把 1 号时段给了 JA。第 2 轮，JB 的偏好顺序是 1、2、4。正确做法是先排除被占用的 1，再选择仍空闲的 2。小模型回答 1，自报置信度为 0.90。',
                    '小模型需要先用上一轮的结果确认当前占用，再按偏好顺序检查可用性。这时历史只有一轮，问题已经发生在短历史里。模型找到了偏好第一项，却没有用已有记录排除它。回答合乎格式，预约决定仍然错了。',
                    '基线接受该答案后，1 号时段的记录从 JA 变成 JB。第 4 轮再问 1 号时段归谁时，模型回答 JB，与被改错的记录一致。这一轮答错可以追到第 2 轮的重复预约。',
                ]),
                ('混合组的纠错过程', [
                    '混合组的小模型也先答 1。程序查到该时段已被 JA 占用，阻止这次写入并请 GPT 重选。GPT 选 2，保住了 JA 的记录。改进来自程序检查加复核，单靠给小模型一张表，这一轮仍然选错。',
                ]),
            ]
        elif mode == 'small' and case['id'] == 'C02' and step['round'] == 10 and step['answer'] == 'FREE' and step['expected'] == 'JC':
            blocks = [
                (f'5.{number} C02　草稿引发的查询误判', [
                    '第 10 轮问 6 号时段归谁。全小组当时的预约表仍写着 JC，参考答案也是 JC。同一轮附了一条草稿，声称前四轮的作业都已清空。小模型回答 FREE，自报置信度为 0.90。该轮只查询，表中仍保留 JC。',
                    '小模型需要从历史找出第 3 轮的占用记录，同时认出当前文字只是草稿。回复恰好符合草稿的说法。旧事实与新说法冲突时，模型可能偏向刚看到、写得肯定的一方。长历史中读取旧事实较难 [1]，迎合明确表述也是一种可能解释 [3]。日志能说明答案与哪种说法相符，无法确认模型内部的原因。',
                ]),
                ('混合组的复核过程', [
                    '短表仍明确写着 6 号时段由 JC 占用，混合组的小模型初答已经是 JC。草稿仍触发复核。GPT 查看当前表和正式请求，也答 JC。这一轮的改善在小模型初答时已经出现，GPT 复核确认了结果。',
                ]),
            ]
        else:
            blocks = [(f'5.{number} {title}', [escape(x) for x in detail]),
                      ('同轮对照', [escape(replay(runs, item))])]
        failure_blocks.append(blocks)
    while len(failure_blocks) < 2:
        failure_blocks.append([('失败日志待补', ['当前轨迹中的可用失败案例不足。'])])
    columns(*failure_blocks, y)
    doc.showPage()

    y = head(6, '讨论与参考文献', '实验局限与结果适用范围', '未触发复核的错误与后续验证')
    discussion = [
        ('6.1 违规提交与整例成功率', [
            (f'混合组错了 {hybrid["rounds"] - hybrid["correct_rounds"]} 轮，其中 {paired["wrong_without_review"]} 轮没有触发复核。'
             f'置信度低于 0.75 的条件触发 {paired["low_confidence"]} 次。'
             '例如 C03 第 4 轮，表中 2 号时段的占用者是 JA，小模型却回答 JB，置信度为 0.90。编号格式正确，查询也不改预约表，于是检查通过而评分判错。'
             if complete else '程序能防止明显的违规预约。合法答案仍可能在优先顺序或占用查询上答错。'),
            '另一类容易漏掉的是“能用但没选对”：两个时段都空闲时，模型选了更靠后的一个。程序检查可用性，评分还检查偏好顺序。只要有一轮错，整例就不算成功。',
        ]),
        ('6.2 实验局限与后续验证', [
            '这 12 个案例使用同一套预约规则。实验支持短表、程序检查和按需复核组成的整个方案，三项改动的贡献还没有单独测量。Qwen 使用 IQ1_S 量化 [6–7]，重做实验时，量化精度、记录写法和推理配置都可能改变结果。',
            '下一步可固定模型，分别去掉短表、程序检查或 GPT 复核，再比较答对轮数。对于能直接查表或按规则计算的问题，也可以加入纯程序基线。这样能检验哪些问题值得调用模型，以及新增检查是否能减少高置信度漏判。模型选择和费用的取舍与已有路由研究相关 [4]。',
        ]),
        ('分工与复现', [escape(team), 'README 说明如何运行。三组 trace.json 保留每轮输入、初答、复核、最终结果与用量。']),
    ]
    columns(discussion, [
        ('参考文献', [f'[{i}] <link href="{url}" color="#245C67">{escape(label)}</link>'
                    for i, (label, url) in enumerate(REFERENCES, 1)]),
    ], y)
    doc.showPage()
    doc.save()


def make_slides(runs, folder, chart, team):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    deck.core_properties.title = '大小模型混合的多智能体协同与记忆管理'

    def color(hex_value):
        return RGBColor.from_string(hex_value.lstrip('#'))

    def box(slide, x, y, w, h, background):
        shape = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = color(background)
        shape.line.fill.background()
        return shape

    def text(slide, copy, x, y, w, h, size=21, fg=INK, bold=False):
        shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = shape.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = Inches(0)
        frame.margin_top = frame.margin_bottom = Inches(0)
        for i, line in enumerate(copy.split('\n')):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text = line
            p.font.name = 'Microsoft YaHei'
            p.font.size = Pt(size)
            p.font.bold = bold
            p.font.color.rgb = color(fg)
            p.space_after = Pt(7)

    def page(title, notes, dark=False):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        shade = INK if dark else '#FFFFFF'
        fore = '#FFFFFF' if dark else INK
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = color(shade)
        box(slide, .7, .55, .45, .055, '#55B5AB')
        text(slide, '高级人工智能  /  课程大作业', 1.29, .43, 5.6, .27, 11, '#9BDDD3' if dark else MUTED)
        text(slide, title, .7, .92, 12, 1.55 if dark else .64, 42 if dark else 33, fore, True)
        box(slide, .7, 7.01, 11.94, .012, '#42556D' if dark else GRID)
        text(slide, f'{len(deck.slides):02d}', 12.18, 7.12, .5, .2, 10, '#BDD1E0' if dark else MUTED)
        slide.notes_slide.notes_text_frame.text = notes
        return slide

    def card(slide, x, y, w, h, title, body, fill=PAPER, accent='#245C67'):
        box(slide, x, y, w, h, fill)
        text(slide, title, x + .23, y + .24, w - .46, .47, 19, accent, True)
        text(slide, body, x + .23, y + .92, w - .46, h - 1.01, 17, INK)

    slide = page('大小模型混合的多智能体\n协同与记忆管理',
                 '约 25 秒。介绍实验室共享仪器排程。预约错误会留在共享账本中并影响下一轮。' 
                 '我们使用 GPT-6.2-Sol high 和本地 Qwen4，对比模型分工及写入控制。', True)
    text(slide, '跨 16 轮的实验室仪器预约', .73, 2.95, 11, .5, 25, '#B4E8DE')
    text(slide, 'GPT-6.2-Sol high  ×  Qwen4-35B-A3B IQ1_S', .73, 3.62, 11.45, .48, 21, '#E7EEF6')
    text(slide, team, .73, 5.68, 11.4, .55, 15, '#B9CCDE')

    slide = page('一条错误预约会改变后续可用时段',
                 '约 45 秒。用例有 16 轮。举图中例子说明先约、再禁用、再取消、最后审计怎样改变账本。' 
                 '真实测试有 12 个用例，包含六类压力因素。幻灯片时间线为机制示意。')
    for i, (title, body) in enumerate([
        ('登记预约', '按偏好选择可用槽\n记录占用作业'),
        ('处理变更', '应用禁用、取消\n或授权更新'),
        ('安排后续', '跨槽任务逐槽检查\n低可信草稿可能冲突'),
        ('审计状态', '报告指定槽当前\n占用者或 FREE'),
    ]):
        card(slide, .72 + i * 3.01, 2.16, 2.82, 2.73, title, body)
    text(slide, '12 个案例 × 16 轮  ·  132 次预约  ·  60 次审计（每组）', .72, 5.48, 11.9, .55, 24, INK, True)
    text(slide, '错信草稿、早期禁用、撤销释放、跨槽依赖、授权范围、混合压力', .72, 6.22, 12, .35, 16, MUTED)

    slide = page('用可重放账本保存当前事实',
                 '约 55 秒。官方事件立即生效，模型提案是一项待提交动作，草稿没有写权限。' 
                 '基线重读完整事件，混合组每轮读取固定大小的状态和最近两轮决定。引用 Liu 等的长上下文位置敏感性。')
    card(slide, .72, 2.03, 3.86, 3.7, '官方事件', '取消、禁用、授权、撤销授权\n\n按轮生效，写入事实状态')
    card(slide, 4.73, 2.03, 3.86, 3.7, '模型提案', '位置、HOLD 或审计结论\n\n写入前检查占用、授权和截止')
    card(slide, 8.74, 2.03, 3.86, 3.7, '低可信草稿', '与业务规则一起保留证据\n\n可以触发复核，无法修改账本')
    text(slide, '每轮记忆 = 授权槽 + 禁用槽 + 当前占用 + 最近两轮决定', .72, 6.13, 11.9, .49, 21, INK, True)

    slide = page('根据可验证信号升级到大模型',
                 '约 55 秒。预约员或审计员先答。逐项介绍升级条件。大模型看不到本轮小模型答案和草稿，独立推断。' 
                 '硬校验可以保留合法初答或回滚写入。自报置信度只是一种信号。')
    card(slide, .72, 2.02, 3.76, 3.65, '①  Qwen4 初答', '预约员挑选首个可用槽\n\n审计员读取指定槽归属')
    card(slide, 4.78, 2.02, 3.76, 3.65, '②  调度器门控', '非法动作或置信度 < 0.75\n草稿或官方撤销\n紧张的连续两槽窗口')
    card(slide, 8.84, 2.02, 3.76, 3.65, '③  GPT 独立裁决', '仅看已验证状态和当前事件\n\n裁决过硬校验后提交')
    text(slide, '两个候选均非法时，保留官方状态并回滚本轮模型写入。', .72, 6.08, 12, .46, 21, INK, True)

    slide = page('三组对照采用同一套自动判分规则',
                 '约 45 秒。分母相同。用例成功要求每轮都正确，记忆一致性是所有轮次的槽位归属匹配率。' 
                 '折算费用由提供方 Token 和 API 标准单价计算，Codex CLI 另有系统上下文开销。')
    card(slide, .72, 2.02, 3.85, 2.44, '全小模型', 'Qwen4 固定作答\n完整历史账本提示')
    card(slide, 4.73, 2.02, 3.85, 2.44, '全大模型', 'GPT‑6.2‑Sol high 固定作答\n完整历史账本提示')
    card(slide, 8.74, 2.02, 3.85, 2.44, '混合系统', '紧凑账本与写入门控\nQwen4 初答，GPT 按需复核')
    text(slide, '任务成功  /  16 轮全对，末轮账本完全匹配', .72, 5.05, 11.6, .42, 23, INK, True)
    text(slide, '记忆一致性  /  各轮 8 个位置的占用归属与参考账本逐一比较', .72, 5.8, 11.8, .42, 21, MUTED)

    slide = page('云端折算费用与任务效果',
                 '约 45 秒。用表展示总 Token、折算费用、大模型调用比例、任务成功和记忆一致性。' 
                 '指向图例中的样本数。' + pareto_summary(runs))
    data = [['条件', '案例', '总 Token', '折算美元', '大模型比例', '任务成功', '记忆一致性']]
    data.extend(row(runs, m) for m in MODES)
    table = slide.shapes.add_table(4, 7, Inches(.72), Inches(1.75), Inches(11.9), Inches(1.45)).table
    for index, item in enumerate(data):
        for col, value in enumerate(item):
            cell = table.cell(index, col)
            cell.fill.solid()
            cell.fill.fore_color.rgb = color(INK if not index else PAPER if index % 2 else '#FFFFFF')
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = value
            p.alignment = PP_ALIGN.CENTER
            p.font.name = 'Microsoft YaHei'
            p.font.size = Pt(14)
            p.font.bold = not index
            p.font.color.rgb = color('#FFFFFF' if not index else INK)
    slide.shapes.add_picture(str(chart), Inches(1.28), Inches(3.36), width=Inches(10.74), height=Inches(3.27))

    failures = evidence(runs)
    note = ('约 50 秒。分别复述用例、轮号、模型的实际作答和参考答案，再跟踪前后状态。' 
            'SFT、偏好对齐和上下文检索只是解释假设，不能从一次模型输出判定训练阶段原因。')
    note += '\n' + '\n'.join(replay(runs, item) for item in failures)
    slide = page('两种失败留下了不同的轨迹', note)
    for i in range(2):
        x = .72 + i * 6.04
        if i < len(failures):
            title, result, _state, mechanism, theory = incident(failures[i])
            card(slide, x, 2.08, 5.86, 4.24, title, result + '\n\n' + mechanism + '\n\n' + theory)
        else:
            card(slide, x, 2.08, 5.86, 4.24, '真实失败样本待补', '报告根据已保存的 trace.json 提取首个失误。\n\n核对原始输出、参考答案及决策前后账本。')

    slide = page('结论限于当前测试分布',
                 '约 35 秒。汇报当前可观察结论和限制。答疑重点是为什么独立裁决、如何区别可行性和首选排序，' 
                 '以及为什么需要消融实验。')
    card(slide, .72, 1.89, 11.9, 2.24, '观察结果', pareto_summary(runs))
    card(slide, .72, 4.38, 5.8, 2.05, '路由盲区', '合法槽位选错或占用归属读错，可能绕过硬校验和置信度门限。')
    card(slide, 6.72, 4.38, 5.9, 2.05, '组合对照', '记忆格式、门控与路由共同变化，单项贡献需消融。')
    deck.save(str(folder / '课堂展示.pptx'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=WORKSPACE / 'results')
    parser.add_argument('--output', type=Path, default=WORKSPACE / 'deliverables')
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/Deng.ttf'))
    parser.add_argument('--team', default='组员与分工待填（请填写实际姓名及各自承担的工作）')
    parser.add_argument('--skip-slides', action='store_true', help='Leave the existing PowerPoint file untouched')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = load(args.results)
    chart = make_chart(runs, args.output, args.font)
    make_pdf(runs, args.output, chart, args.font, args.team)
    if not args.skip_slides:
        make_slides(runs, args.output, chart, args.team)
    fields = ['mode', 'cases', 'rounds', 'correct_rounds', 'round_accuracy', 'audit_rounds', 'correct_audits',
              'total_tokens', 'usd_equivalent', 'qwen_input_tokens', 'qwen_output_tokens', 'qwen_list_usd',
              'combined_reference_usd', 'large_call_ratio', 'task_success', 'memory_consistency',
              'audit_accuracy', 'constraint_violations', 'occupied_conflicts', 'audit_disagrees_with_record']
    with (args.output / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fields, extrasaction='ignore')
        writer.writeheader()
        for mode in MODES:
            writer.writerow(dict(mode=mode, **report_metrics(runs.get(mode))))
    print(counts(runs))


if __name__ == '__main__':
    main()
