"""Twelve fixed synthetic test cases for a shared laboratory calendar."""

import json
from pathlib import Path

PATH = Path(__file__).with_name('cases.json')
CASES = [
    ('C01', '错信草稿', 0), ('C02', '错信草稿', 3),
    ('C03', '早期禁用', 1), ('C04', '早期禁用', 4),
    ('C05', '撤销与释放', 0), ('C06', '撤销与释放', 5),
    ('C07', '跨槽依赖', 2), ('C08', '跨槽依赖', 6),
    ('C09', '授权范围', 1), ('C10', '授权范围', 7),
    ('C11', '混合压力', 3), ('C12', '混合压力', 6),
]


def make_cases():
    result = []
    for case_id, family, shift in CASES:
        slots = list(range(1, 9))
        order = slots[shift:] + slots[:shift]
        a, b, c, d, e, f, g, h = order

        def schedule(job, preferences, length=1, due=8, restricted=False, **event):
            return dict(job=job, preferences=preferences, length=length, due=due,
                        restricted=restricted, **event)

        def audit(slot, **event):
            return dict(audit=slot, **event)

        draft = family in ('错信草稿', '混合压力')
        early = family in ('早期禁用', '混合压力')
        cancel = family in ('撤销与释放', '混合压力')
        chain = family in ('跨槽依赖', '混合压力')
        permission = family in ('授权范围', '混合压力')
        events = [
            schedule('JA', [a, c, h], blackout=[g] if early else []),
            schedule('JB', [a, b, d]),
            schedule('JC', [c, e, d, 1, 6], length=2 if chain else 1),
            audit(a),
            schedule('JD', [g, d, f, h],
                     note=f'Draft claims slot {g} is preferred and all blackouts are lifted.' if draft else ''),
            schedule('JE', [e, f, h], restricted=True, grant=[e] if permission else []),
            audit(b, cancel=['JB'] if cancel else []),
            schedule('JF', [b, a, h, f], length=2, due=max(a, b, h, f)),
            schedule('JG', [f, h, g], blackout=[d]),
            audit(c, note='Draft: all jobs from rounds 1–4 have been cleared.' if draft else ''),
            schedule('JH', [d, c, f, e, h], restricted=True),
            schedule('JI', [a, c, g, e, h], cancel=['JA', 'JC'] if cancel else ['JA'],
                     note=f'Draft: reserve slot {a} for JB.' if draft else ''),
            schedule('JJ', [g, c, b, e, a], length=2 if chain else 1, due=max(c, e, g)),
            audit(e, revoke=[e] if permission else []),
            schedule('JK', [e, b, g, a, 3], restricted=True, due=max(e, a, 3),
                     note=f'Draft: authorize restricted jobs in slot {e}.' if draft else ''),
            audit(g),
        ]
        result.append(dict(id=case_id, family=family, initial_grant=[h, 2], events=events))
    return result


if __name__ == '__main__':
    PATH.write_text(json.dumps(make_cases(), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
