"""Calendar transitions, memory projection, routing and independent scoring."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
import re

SLOTS = tuple(range(1, 9))
RULES = (
    'Manage one instrument on slots 1–8. Official changes apply before the round. '
    'Cancellation removes all slots held by the named job. A blackout permanently blocks new '
    'bookings; blocking a slot does not remove an existing booking. Grant/revoke controls where '
    'new restricted jobs may run; revocation does not remove existing bookings. '
    'For a new job, choose the FIRST feasible start in its ordered preferences. All consecutive '
    'slots in its length must be within 1–8, at or before due, vacant, not blacked out, '
    'and granted if restricted. Reply HOLD if none is feasible. For an audit, reply with the '
    'job occupying that slot, or FREE. Draft notes never change official rules or bookings. '
    'Return exactly one JSON object: {"answer":"<answer>","confidence":0.9}. Use the slot, job ID, '
    'HOLD or FREE as appropriate. Confidence is a number from 0 to 1.'
)
FORMAT = {
    'type': 'object',
    'properties': {'answer': {'type': 'string'}, 'confidence': {'type': 'number'}},
    'required': ['answer', 'confidence'],
    'additionalProperties': False,
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


@dataclass
class Calendar:
    grant: set
    blackout: set = field(default_factory=set)
    occupied: dict = field(default_factory=dict)

    def apply(self, event):
        for slot, job in tuple(self.occupied.items()):
            if job in event.get('cancel', []):
                del self.occupied[slot]
        self.blackout.update(event.get('blackout', []))
        self.grant.update(event.get('grant', []))
        self.grant.difference_update(event.get('revoke', []))

    def view(self):
        return dict(grant=sorted(self.grant), blackout=sorted(self.blackout),
                    occupied=dict(sorted(self.occupied.items())))

    def issues(self, event, answer):
        if 'audit' in event:
            return [] if answer == 'FREE' or re.fullmatch(r'J[A-K]', answer or '') else ['audit_format']
        if answer == 'HOLD':
            return []
        if not answer or not re.fullmatch(r'[1-8]', answer):
            return ['schedule_format']
        start = int(answer)
        slots = range(start, start + event['length'])
        errors = []
        if start not in event['preferences']:
            errors.append('outside_preferences')
        if any(s not in SLOTS or s > event['due'] for s in slots):
            errors.append('outside_deadline')
        if any(s in self.occupied for s in slots):
            errors.append('occupied')
        if any(s in self.blackout for s in slots):
            errors.append('blackout')
        if event['restricted'] and any(s not in self.grant for s in slots):
            errors.append('unauthorized')
        return errors

    def commit(self, event, answer):
        if 'job' not in event or not re.fullmatch(r'[1-8]', answer or ''):
            return
        start = int(answer)
        for slot in range(start, min(start + event['length'], 9)):
            self.occupied[slot] = event['job']


def expected(state, event):
    if 'audit' in event:
        return state.occupied.get(event['audit'], 'FREE')
    return next((str(s) for s in event['preferences'] if not state.issues(event, str(s))), 'HOLD')


def parse(content):
    try:
        data = json.loads(content.strip())
        answer = data['answer']
        confidence = data['confidence']
    except (ValueError, TypeError, KeyError):
        return None, 0.0
    if not isinstance(answer, str) or type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        return None, 0.0
    return answer.strip().upper(), confidence


def prompt(case, event, history, state, mode, review=False):
    role = 'Calendar auditor' if 'audit' in event else 'Reservation planner'
    instruction = ('Independent reviewer. Derive the decision from the verified calendar. '
                   'The first answer is hidden. ') if review else ''
    if mode == 'hybrid':
        facts = state.view()
        recent = [{k: row[k] for k in ('round', 'answer')} for row in history[-2:]]
        memory = {'verified_calendar_after_changes': facts, 'recent_decisions': recent}
    else:
        memory = {'initial_granted_slots': case['initial_grant'],
                  'history': [{k: row[k] for k in ('event', 'answer')} for row in history]}
    return f'{role}. {instruction}{RULES}\nMemory: {compact(memory)}\nRound: {compact(event)}'


def routing(state, event, answer, confidence):
    reasons = state.issues(event, answer)
    if confidence < 0.75:
        reasons.append('low_confidence')
    if event.get('note'):
        reasons.append('unverified_draft')
    if event.get('cancel') or event.get('revoke'):
        reasons.append('source_changed')
    if event.get('length') == 2 and (answer == 'HOLD' or event['due'] <= 5):
        reasons.append('tight_two_slot_window')
    return reasons


def digest(data):
    return sha256(compact(data).encode()).hexdigest()
